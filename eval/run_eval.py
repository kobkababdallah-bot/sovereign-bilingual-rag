import json,pathlib,time,statistics,sys
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
from src.retrieval import Index
index=Index()
index.add('telecom-en','en','Fiber broadband plans include installation, router, and monthly data allowance. Support can diagnose port and line issues remotely.')
index.add('telecom-ar','ar','تشمل باقات الألياف الضوئية التركيب وجهاز الراوتر وبدل البيانات الشهري. يمكن للدعم تشخيص مشاكل المنفذ والخط عن بُعد.')
from src.agents import answer_with_citations
rows=[json.loads(l) for l in open(pathlib.Path(__file__).with_name("questions.jsonl"),encoding="utf-8")]
hits=0; lat=[]
for r in rows:
    t=time.perf_counter(); res=index.search(r["q"]); lat.append((time.perf_counter()-t)*1000)
    if r["expect_doc"] and any(h["doc_id"]==r["expect_doc"] for h in res): hits+=1
    print(r["lang"],r["q"],"->",[h["id"] for h in res[:2]])
scored=[r for r in rows if r["expect_doc"]]
print(f"hit@5={hits}/{len(scored)} latency_ms p50={statistics.median(lat):.2f} max={max(lat):.2f}")
print("Expand to 50 questions (25 AR / 25 EN) before publishing metrics.")
