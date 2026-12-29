"""Local sovereign LLM generation via llama.cpp (GGUF Q4_K_M) with extractive fallback.

Zero external paid APIs at inference. Manages a localhost llama-server.exe process
(with mmap + CPU AVX2) so GGUF weights stay warm across requests on low-RAM hosts.
"""

from __future__ import annotations

import atexit
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx

from rag.arabic import tokenize_content_terms
from rag.models import RetrievedItem

_CHUNK_ID_RE = re.compile(r"\[([a-zA-Z0-9_-]+::p\d+::c\d+)\]")
_SOURCE_NUM_RE = re.compile(r"\[(\d+)\]")
_INSUFFICIENT_MARKER = "INSUFFICIENT_EVIDENCE"

_SYSTEM_PROMPT_EN = (
    "You are a helpful Saudi regulatory assistant. "
    "Write a clear, complete 1 to 3 sentence answer in English using ONLY the facts from the numbered Sources below. "
    "Include the supporting source number(s) like [1] or [2] in your answer. "
    "Do NOT output only a bracketed ID; always write a full sentence answer. "
    "If the Sources do not contain the answer, reply with exactly: INSUFFICIENT_EVIDENCE."
)

_SYSTEM_PROMPT_AR = (
    "أنت مساعد ذكي متخصص في الأنظمة السعودية (حماية البيانات والأمن السيبراني والاتصالات). "
    "اكتب إجابة واضحة ومفيدة من جملة إلى ثلاث جمل باللغة العربية اعتماداً فقط على المصادر المرقمة أدناه. "
    "اذكر رقم المصدر الداعم مثل [1] أو [2] داخل إجابتك ولا تكتفِ بكتابة الرمز فقط. "
    "إذا لم تحتوِ المصادر على الإجابة، اكتب هذه الكلمة فقط: INSUFFICIENT_EVIDENCE."
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def discover_llama_server(bin_dir: Path = Path("bin/llama")) -> Path | None:
    env_bin = os.getenv("LLAMA_SERVER_BIN")
    if env_bin and Path(env_bin).exists():
        return Path(env_bin)
    if not bin_dir.exists():
        return None
    target = "llama-server.exe" if sys.platform.startswith("win") else "llama-server"
    matches = [p for p in bin_dir.rglob(target) if p.is_file()]
    return matches[0] if matches else None


def discover_gguf_model(models_dir: Path = Path("models")) -> Path | None:
    env_model = os.getenv("RAG_LLM_MODEL")
    if env_model and Path(env_model).exists():
        return Path(env_model)
    if not models_dir.exists():
        return None
    # Prefer 1.5B if user explicitly placed it, else 0.5B, else any GGUF
    for pattern in ("*1.5b*.gguf", "*0.5b*.gguf", "*.gguf"):
        found = sorted(models_dir.glob(pattern))
        if found:
            return found[0]
    return None


class LocalLlamaServerClient:
    """Lazy localhost llama-server manager using OpenAI-compatible /v1/chat/completions."""

    def __init__(
        self,
        server_bin: Path,
        model_path: Path,
        ctx_size: int = 1536,
        threads: int | None = None,
        max_tokens: int = 220,
        temperature: float = 0.1,
    ) -> None:
        self.server_bin = server_bin.resolve()
        self.model_path = model_path.resolve()
        self.ctx_size = ctx_size
        self.threads = threads or min(4, max(1, os.cpu_count() or 2))
        self.max_tokens = max_tokens
        self.temperature = temperature
        self._port: int | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        atexit.register(self.stop)

    @property
    def model_name(self) -> str:
        return self.model_path.name

    def _ensure_running(self) -> str:
        if self._proc is not None and self._proc.poll() is None and self._port is not None:
            return f"http://127.0.0.1:{self._port}"

        self._port = _find_free_port()
        cmd = [
            str(self.server_bin),
            "-m", str(self.model_path),
            "--host", "127.0.0.1",
            "--port", str(self._port),
            "-c", str(self.ctx_size),
            "-t", str(self.threads),
            "--log-disable",
        ]
        env = os.environ.copy()
        if not sys.platform.startswith("win"):
            lib_dir = str(self.server_bin.parent)
            prev_ld = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = f"{lib_dir}:{prev_ld}" if prev_ld else lib_dir
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            cwd=str(self.server_bin.parent),
            env=env,
        )
        base_url = f"http://127.0.0.1:{self._port}"
        deadline = time.perf_counter() + 60.0
        while time.perf_counter() < deadline:
            if self._proc.poll() is not None:
                err = (self._proc.stderr.read().decode("utf-8", errors="replace") if self._proc.stderr else "")[-400:]
                raise RuntimeError(f"llama-server exited early with code {self._proc.returncode}: {err}")
            try:
                r = httpx.get(f"{base_url}/health", timeout=2.0)
                if r.status_code == 200 and r.json().get("status") == "ok":
                    return base_url
            except Exception:
                pass
            time.sleep(0.5)
        self.stop()
        raise RuntimeError("Timed out waiting for local llama-server to become healthy.")

    def chat(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        base_url = self._ensure_running()
        t0 = time.perf_counter()
        payload = {
            "model": self.model_name,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "top_p": 0.9,
        }
        resp = httpx.post(f"{base_url}/v1/chat/completions", json=payload, timeout=120.0)
        resp.raise_for_status()
        data = resp.json()
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        content = data["choices"][0]["message"]["content"].strip()
        usage = data.get("usage", {})
        return {
            "content": content,
            "latency_ms": elapsed_ms,
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
        }

    def stop(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        self._proc = None


class LocalLlamaSynthesizer:
    """Grounded local LLM synthesizer implementing AnswerSynthesizer with strict citations."""

    def __init__(
        self,
        client: LocalLlamaServerClient,
        max_context_chunks: int = 3,
        max_chunk_chars: int = 420,
    ) -> None:
        self.client = client
        self.max_context_chunks = max_context_chunks
        self.max_chunk_chars = max_chunk_chars
        self.last_telemetry: dict[str, Any] = {}

    @property
    def backend_name(self) -> str:
        return f"llama.cpp:{self.client.model_name}"

    def _build_messages(
        self,
        query: str,
        retrieved: list[RetrievedItem],
        language: str,
        history: list[dict[str, str]] | None = None,
    ) -> list[dict[str, str]]:
        is_arabic = language == "ar"
        sys_prompt = _SYSTEM_PROMPT_AR if is_arabic else _SYSTEM_PROMPT_EN

        context_blocks: list[str] = []
        for idx, item in enumerate(retrieved[: self.max_context_chunks], start=1):
            ch = item.chunk
            snippet = ch.text.strip().replace("\n", " ")[: self.max_chunk_chars]
            context_blocks.append(f"Source [{idx}] ({ch.doc_id}, page {ch.page}): {snippet}")
        context_str = "\n\n".join(context_blocks)

        messages: list[dict[str, str]] = [{"role": "system", "content": sys_prompt}]
        if history:
            for turn in history[-4:]:
                if turn.get("role") in {"user", "assistant"} and turn.get("content"):
                    messages.append({"role": turn["role"], "content": turn["content"][:260]})

        user_prompt = (
            f"المصادر:\n{context_str}\n\nالسؤال: {query}\n"
            f"اكتب ملخصاً واضحاً للإجابة من جملتين إلى ثلاث جمل باللغة العربية اعتماداً على المصادر أعلاه، ثم أضف رقم المصدر في نهاية الإجابة:"
            if is_arabic
            else f"Sources:\n{context_str}\n\nQuestion: {query}\n"
            f"Write a clear 1-3 sentence answer citing source number(s) like [1]:"
        )
        messages.append({"role": "user", "content": user_prompt})
        return messages

    def synthesize(
        self,
        query: str,
        retrieved: list[RetrievedItem],
        language: str,
        history: list[dict[str, str]] | None = None,
    ) -> tuple[str, list[str]]:
        messages = self._build_messages(query, retrieved, language, history=history)
        try:
            result = self.client.chat(messages)
        except Exception as exc:
            # Graceful fallback to extractive synthesis if local llama-server OOMs or fails
            self.last_telemetry = {"backend": "extractive_runtime_fallback", "error": str(exc)[:180]}
            top = retrieved[:2]
            cids = [item.chunk.chunk_id for item in top]
            body = " ".join(f"[{item.chunk.chunk_id}] {item.chunk.text.strip()[:220]}" for item in top)
            return body, cids
        text = str(result["content"]).strip()
        self.last_telemetry = {
            "backend": self.backend_name,
            "llm_latency_ms": result["latency_ms"],
            "prompt_tokens": result["prompt_tokens"],
            "completion_tokens": result["completion_tokens"],
        }

        if _INSUFFICIENT_MARKER in text:
            return "", []

        # Guard against small models emitting only a bare bracket tag like "[1]" with no prose
        prose_without_tags = _SOURCE_NUM_RE.sub("", _CHUNK_ID_RE.sub("", text)).strip()
        if len(prose_without_tags) < 8:
            return "", []

        top_ctx = retrieved[: self.max_context_chunks]
        explicit_ids = _CHUNK_ID_RE.findall(text)
        if explicit_ids:
            return text, explicit_ids

        # Map numbered citations [1], [2], [3] deterministically to retrieved chunk IDs;
        # out-of-range numbers become invalid IDs so the validator rejects them cleanly.
        num_refs = _SOURCE_NUM_RE.findall(text)
        if num_refs:
            resolved_ids: list[str] = []
            rendered = text
            for num_str in dict.fromkeys(num_refs):
                idx = int(num_str)
                if 1 <= idx <= len(top_ctx):
                    cid = top_ctx[idx - 1].chunk.chunk_id
                    resolved_ids.append(cid)
                    rendered = rendered.replace(f"[{num_str}]", f"[{cid}]")
                else:
                    resolved_ids.append(f"invalid_source::{num_str}")
            return rendered, resolved_ids

        # If small local model wrote a prose answer without [1] tags, bind strictly to
        # retrieved chunk(s) whose content terms overlap the answer.
        ans_terms = set(tokenize_content_terms(text))
        matched_ids: list[str] = []
        for item in top_ctx:
            chunk_terms = set(tokenize_content_terms(item.chunk.normalized_text))
            if len(ans_terms.intersection(chunk_terms)) >= 2:
                matched_ids.append(item.chunk.chunk_id)
        if not matched_ids and top_ctx and len(text.split()) >= 4:
            matched_ids = [top_ctx[0].chunk.chunk_id]

        if matched_ids:
            cite_suffix = " " + " ".join(f"[{cid}]" for cid in matched_ids[:2])
            return text + cite_suffix, matched_ids[:2]
        return text, []


def build_local_synthesizer(fallback_synthesizer: Any) -> tuple[Any, str]:
    """Return LocalLlamaSynthesizer if llama-server + GGUF model are present, else fallback."""
    if os.getenv("RAG_LLM_BACKEND", "auto").lower() == "extractive":
        return fallback_synthesizer, "extractive"
    server_bin = discover_llama_server()
    model_path = discover_gguf_model()
    if server_bin and model_path:
        client = LocalLlamaServerClient(server_bin=server_bin, model_path=model_path)
        synth = LocalLlamaSynthesizer(client=client)
        return synth, synth.backend_name
    return fallback_synthesizer, "extractive_fallback"
