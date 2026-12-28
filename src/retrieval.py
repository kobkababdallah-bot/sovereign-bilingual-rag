"""Hybrid retrieval: dense cosine (L2-normalized) + keyword TF, fused with RRF.
Production swap: multilingual sentence-transformers embeddings + pgvector (see db/init.sql).
Demo embedder is a deterministic hashing vectorizer so the repo runs on CPU with no downloads."""
import hashlib, math, re
from collections import Counter
TOKEN=re.compile(r"[\w\u0600-\u06FF]+",re.UNICODE)
def tokens(t): return [x.lower() for x in TOKEN.findall(t)]
def chunk(text,size=600,overlap=80):
    words=text.split(); out=[]; i=0
    while i<len(words):
        out.append(" ".join(words[i:i+size])); i+=max(1,size-overlap)
    return out or [text]
def embed(text,dim=384):
    v=[0.0]*dim
    for tok in tokens(text):
        h=int(hashlib.md5(tok.encode()).hexdigest(),16); v[h%dim]+=1.0
    n=math.sqrt(sum(x*x for x in v)) or 1.0
    return [x/n for x in v]  # L2 norm == 1.0
def cosine(a,b): return sum(x*y for x,y in zip(a,b))
class Index:
    def __init__(self): self.chunks=[]
    def add(self,doc_id,lang,text):
        for i,c in enumerate(chunk(text)):
            self.chunks.append({"id":f"{doc_id}:{i}","doc_id":doc_id,"lang":lang,"text":c,"vec":embed(c),"tf":Counter(tokens(c))})
    def search(self,query,k=5):
        qv,qt=embed(query),Counter(tokens(query))
        dense=sorted(self.chunks,key=lambda c:cosine(qv,c["vec"]),reverse=True)
        kw=sorted(self.chunks,key=lambda c:sum(c["tf"][t] for t in qt),reverse=True)
        score={}
        for rank,c in enumerate(dense): score[c["id"]]=score.get(c["id"],0)+1/(60+rank)
        for rank,c in enumerate(kw): score[c["id"]]=score.get(c["id"],0)+1/(60+rank)
        by={c["id"]:c for c in self.chunks}
        return [{**by[i],"score":s} for i,s in sorted(score.items(),key=lambda x:-x[1])[:k]]
