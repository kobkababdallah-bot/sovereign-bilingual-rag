from fastapi import FastAPI
from pydantic import BaseModel
from .retrieval import Index
from .agents import route, answer_with_citations
from .guardrails import check_input, redact
app=FastAPI(title="Sovereign Bilingual RAG")
index=Index()
# Seed corpus: replace with real AR/EN telecom docs; keep provenance in data/README
index.add("telecom-en","en","Fiber broadband plans include installation, router, and monthly data allowance. Support can diagnose port and line issues remotely.")
index.add("telecom-ar","ar","تشمل باقات الألياف الضوئية التركيب وجهاز الراوتر وبدل البيانات الشهري. يمكن للدعم تشخيص مشاكل المنفذ والخط عن بُعد.")
class ChatIn(BaseModel): question:str
class IngestIn(BaseModel): doc_id:str; lang:str; text:str
@app.get("/health")
def health(): return {"status":"ok","chunks":len(index.chunks)}
@app.post("/ingest")
def ingest(x:IngestIn): index.add(x.doc_id,x.lang,x.text); return {"ingested":x.doc_id}
@app.post("/chat")
def chat(x:ChatIn):
    blocked=check_input(x.question)
    if blocked: return {"answer":blocked,"citations":[],"refused":True,"route":"guardrail"}
    hits=index.search(x.question)
    out=answer_with_citations(x.question,hits); out["answer"]=redact(out["answer"]); out["route"]=route(x.question)
    return out
