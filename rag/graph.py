"""LangGraph stateful RAG workflow with SQLite persistent checkpointer, memory, and HITL flag.

Strictly sovereign: NO web-search agent. Flow:
  guardrail_input -> contextualize -> retrieve -> evidence_gate -> generate -> verify_citations -> finalize
                                                                 \\-> refuse_node (on injection / weak evidence / invalid citations)
"""

from __future__ import annotations

import operator
import re
import sqlite3
from pathlib import Path
from typing import Annotated, Any, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from rag.arabic import detect_language
from rag.citations import validate_and_build_citations
from rag.guardrails import inspect_model_output, inspect_user_input
from rag.pipeline import (
    SovereignRAGPipeline,
    _AR_REFUSAL_INJECTION,
    _AR_REFUSAL_INSUFFICIENT,
    _EN_REFUSAL_INJECTION,
    _EN_REFUSAL_INSUFFICIENT,
)

# Single high-stakes HITL trigger: legal penalties/fines, cross-border data waivers, or breach liability
_HITL_HIGH_STAKES_RE = re.compile(
    r"\b(penalt(?:y|ies)|fine|imprisonment|sanction|legal\s+liability|cross[- ]border\s+transfer|"
    r"transfer\s+outside|breach\s+notification)\b|"
    r"(?:عقوب|غرام|السجن|تسرب\s+البيانات|نقل\s+البيانات.*خارج\s+المملكة)",
    re.IGNORECASE,
)

_ANAPHORA_RE = re.compile(
    r"\b(it|its|that|this|those|they|them|that\s+time|that\s+period|such\s+case)\b|"
    r"(?:ذلك|هذه\s+المدة|عقوبته|عليها|فيها|عنه|لها)",
    re.IGNORECASE,
)


class RAGGraphState(TypedDict):
    query: str
    effective_query: str
    top_k: int
    mode: str
    language: str
    messages: Annotated[list[dict[str, str]], operator.add]
    guardrail_blocked: bool
    injection_blocked: bool
    refusal_reason: str | None
    pii_redacted_types: list[str]
    retrieved: list[dict[str, Any]]
    evidence_sufficient: bool
    needs_human_review: bool
    hitl_reason: str | None
    raw_answer: str
    raw_cited_ids: list[str]
    citations: list[dict[str, Any]]
    invalid_citation_ids_dropped: list[str]
    answer: str
    refused: bool
    generator_backend: str
    llm_telemetry: dict[str, Any]
    route_trace: list[str]


class SovereignRAGGraph:
    """Compiled LangGraph RAG orchestrator backed by SQLite checkpoint persistence."""

    def __init__(
        self,
        pipeline: SovereignRAGPipeline,
        checkpoint_db: Path | str = Path("data/checkpoints.sqlite"),
        generator_backend: str = "extractive",
    ) -> None:
        self.pipeline = pipeline
        self.generator_backend = generator_backend
        self._retrieved_cache: dict[str, list[Any]] = {}

        db_str = str(checkpoint_db)
        if db_str != ":memory:":
            Path(db_str).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_str, check_same_thread=False)
        self.checkpointer = SqliteSaver(self._conn)
        self.graph = self._compile()

    def _compile(self):
        builder = StateGraph(RAGGraphState)

        builder.add_node("guardrail_input", self._node_guardrail_input)
        builder.add_node("contextualize", self._node_contextualize)
        builder.add_node("retrieve", self._node_retrieve)
        builder.add_node("evidence_gate", self._node_evidence_gate)
        builder.add_node("generate", self._node_generate)
        builder.add_node("verify_citations", self._node_verify_citations)
        builder.add_node("refuse", self._node_refuse)
        builder.add_node("finalize", self._node_finalize)

        builder.add_edge(START, "guardrail_input")
        builder.add_conditional_edges(
            "guardrail_input",
            lambda s: "refuse" if s["guardrail_blocked"] else "contextualize",
            {"refuse": "refuse", "contextualize": "contextualize"},
        )
        builder.add_edge("contextualize", "retrieve")
        builder.add_edge("retrieve", "evidence_gate")
        builder.add_conditional_edges(
            "evidence_gate",
            lambda s: "generate" if s["evidence_sufficient"] else "refuse",
            {"generate": "generate", "refuse": "refuse"},
        )
        builder.add_edge("generate", "verify_citations")
        builder.add_conditional_edges(
            "verify_citations",
            lambda s: "refuse" if s["refused"] else "finalize",
            {"refuse": "refuse", "finalize": "finalize"},
        )
        builder.add_edge("refuse", END)
        builder.add_edge("finalize", END)

        return builder.compile(checkpointer=self.checkpointer)

    def _node_guardrail_input(self, state: RAGGraphState) -> dict[str, Any]:
        query = state["query"]
        lang = detect_language(query)
        decision = inspect_user_input(query)
        trace = [*state.get("route_trace", []), "guardrail_input"]
        return {
            "language": lang,
            "effective_query": decision.sanitized_text,
            "guardrail_blocked": decision.blocked,
            "injection_blocked": decision.injection_detected,
            "refusal_reason": decision.reason,
            "pii_redacted_types": list(decision.pii_types),
            "route_trace": trace,
        }

    def _node_contextualize(self, state: RAGGraphState) -> dict[str, Any]:
        query = state["effective_query"]
        history = state.get("messages", [])
        prior_users = [m["content"] for m in history if m.get("role") == "user"]
        effective = query
        # Only enrich retrieval with the previous turn when the follow-up is genuinely
        # under-specified (very short or references an anaphoric pronoun like 'it'/'that time').
        if prior_users and (len(query.split()) <= 5 or _ANAPHORA_RE.search(query)):
            effective = f"{prior_users[-1]} {query}"
        return {
            "effective_query": effective,
            "route_trace": [*state["route_trace"], "contextualize"],
        }

    def _node_retrieve(self, state: RAGGraphState) -> dict[str, Any]:
        top_k = state.get("top_k", 5)
        mode = state.get("mode", "hybrid")
        hits = self.pipeline.retriever.retrieve(state["effective_query"], top_k=top_k, mode=mode)
        cache_key = f"{state['effective_query']}::{top_k}::{mode}"
        self._retrieved_cache[cache_key] = hits
        serialized = [
            {
                "chunk_id": h.chunk.chunk_id,
                "doc_id": h.chunk.doc_id,
                "page": h.chunk.page,
                "language": h.chunk.language,
                "section": h.chunk.section,
                "score": round(h.score, 6),
                "dense_score": round(h.dense_score, 6),
                "keyword_score": round(h.keyword_score, 6),
                "dense_rank": h.dense_rank,
                "keyword_rank": h.keyword_rank,
                "text": h.chunk.text,
            }
            for h in hits
        ]
        return {
            "retrieved": serialized,
            "route_trace": [*state["route_trace"], "retrieve"],
        }

    def _node_evidence_gate(self, state: RAGGraphState) -> dict[str, Any]:
        cache_key = f"{state['effective_query']}::{state.get('top_k', 5)}::{state.get('mode', 'hybrid')}"
        hits = self._retrieved_cache.get(cache_key, [])
        ok = self.pipeline._has_sufficient_evidence(state["effective_query"], hits)
        return {
            "evidence_sufficient": ok,
            "refusal_reason": None if ok else "insufficient_evidence",
            "route_trace": [*state["route_trace"], "evidence_gate"],
        }

    def _node_generate(self, state: RAGGraphState) -> dict[str, Any]:
        cache_key = f"{state['effective_query']}::{state.get('top_k', 5)}::{state.get('mode', 'hybrid')}"
        hits = self._retrieved_cache.get(cache_key, [])
        synth = self.pipeline.synthesizer
        history = state.get("messages", [])

        try:
            # Pass conversation history when synthesizer supports it (LocalLlamaSynthesizer)
            raw_answer, raw_cited = synth.synthesize(
                state["query"], hits, state["language"], history=history
            )
        except TypeError:
            raw_answer, raw_cited = synth.synthesize(state["query"], hits, state["language"])

        telemetry = getattr(synth, "last_telemetry", {})
        hitl_triggered = bool(_HITL_HIGH_STAKES_RE.search(state["query"]))
        hitl_reason = (
            "high_stakes_regulatory_penalty_or_transfer_query" if hitl_triggered else None
        )
        return {
            "raw_answer": raw_answer,
            "raw_cited_ids": raw_cited,
            "needs_human_review": hitl_triggered,
            "hitl_reason": hitl_reason,
            "generator_backend": getattr(synth, "backend_name", self.generator_backend),
            "llm_telemetry": telemetry,
            "route_trace": [*state["route_trace"], "generate"],
        }

    def _node_verify_citations(self, state: RAGGraphState) -> dict[str, Any]:
        cache_key = f"{state['effective_query']}::{state.get('top_k', 5)}::{state.get('mode', 'hybrid')}"
        hits = self._retrieved_cache.get(cache_key, [])
        valid, dropped = validate_and_build_citations(state["raw_cited_ids"], hits)

        if not state["raw_answer"].strip() or not valid:
            return {
                "refused": True,
                "refusal_reason": "insufficient_evidence"
                if not state["raw_answer"].strip()
                else "no_valid_citations",
                "citations": [],
                "invalid_citation_ids_dropped": list(dropped),
                "route_trace": [*state["route_trace"], "verify_citations"],
            }

        out_check = inspect_model_output(state["raw_answer"])
        all_pii = list(dict.fromkeys([*state.get("pii_redacted_types", []), *out_check.pii_types]))
        return {
            "refused": False,
            "answer": out_check.sanitized_text,
            "citations": [
                {
                    "chunk_id": c.chunk_id,
                    "doc_id": c.doc_id,
                    "page": c.page,
                    "language": c.language,
                    "quote": c.quote,
                }
                for c in valid
            ],
            "invalid_citation_ids_dropped": list(dropped),
            "pii_redacted_types": all_pii,
            "route_trace": [*state["route_trace"], "verify_citations"],
        }

    def _node_refuse(self, state: RAGGraphState) -> dict[str, Any]:
        is_arabic = state["language"] == "ar"
        if state.get("injection_blocked"):
            msg = _AR_REFUSAL_INJECTION if is_arabic else _EN_REFUSAL_INJECTION
        else:
            msg = _AR_REFUSAL_INSUFFICIENT if is_arabic else _EN_REFUSAL_INSUFFICIENT
        return {
            "answer": msg,
            "refused": True,
            "citations": [],
            "needs_human_review": False,
            "hitl_reason": None,
            "messages": [
                {"role": "user", "content": state["query"]},
                {"role": "assistant", "content": msg},
            ],
            "route_trace": [*state["route_trace"], "refuse"],
        }

    def _node_finalize(self, state: RAGGraphState) -> dict[str, Any]:
        return {
            "messages": [
                {"role": "user", "content": state["query"]},
                {"role": "assistant", "content": state["answer"]},
            ],
            "route_trace": [*state["route_trace"], "finalize"],
        }

    def invoke(
        self,
        query: str,
        session_id: str = "default",
        top_k: int = 5,
        mode: str = "hybrid",
    ) -> dict[str, Any]:
        config = {"configurable": {"thread_id": session_id}}
        initial: dict[str, Any] = {
            "query": query,
            "effective_query": query,
            "top_k": top_k,
            "mode": mode,
            "language": "en",
            "guardrail_blocked": False,
            "injection_blocked": False,
            "refusal_reason": None,
            "pii_redacted_types": [],
            "retrieved": [],
            "evidence_sufficient": False,
            "needs_human_review": False,
            "hitl_reason": None,
            "raw_answer": "",
            "raw_cited_ids": [],
            "citations": [],
            "invalid_citation_ids_dropped": [],
            "answer": "",
            "refused": False,
            "generator_backend": self.generator_backend,
            "llm_telemetry": {},
            "route_trace": [],
        }
        return self.graph.invoke(initial, config=config)

    def close(self) -> None:
        self._conn.close()
