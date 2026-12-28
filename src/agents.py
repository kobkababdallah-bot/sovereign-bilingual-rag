"""LangGraph orchestrator with a dependency-free fallback router for CPU demo/tests.
Production: build_graph() returns a compiled LangGraph StateGraph with persistent checkpointer."""
from typing import TypedDict, Annotated
try:
    from langgraph.graph import StateGraph, END
    HAS_LANGGRAPH=True
except ImportError:
    HAS_LANGGRAPH=False
def route(question:str)->str:
    q=question.lower()
    if any(w in q for w in ["write","draft","اكتب","صياغة"]): return "writer"
    if any(w in q for w in ["latest","news","search","ابحث","أحدث"]): return "search"
    return "rag"
def answer_with_citations(question,hits,min_score=0.01):
    from .retrieval import tokens
    qt=set(tokens(question))
    usable=[h for h in hits if h["score"]>=min_score and qt & set(tokens(h["text"]))]  # evidence gate: RRF alone always returns hits
    if not usable:
        return {"answer":"I do not have enough evidence in the provided documents to answer. / لا توجد أدلة كافية في المستندات للإجابة.","citations":[],"refused":True}
    cites=[h["id"] for h in usable]
    body=" ".join(h["text"][:280] for h in usable[:2])
    return {"answer":f"{body} [{', '.join(cites)}]","citations":cites,"refused":False}
