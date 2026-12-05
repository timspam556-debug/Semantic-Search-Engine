"""Fixed SciFact test subset: compare BM25 and cross-encoder reranking."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from search_engine.beir import load, fingerprint
from search_engine.retrieval import BM25,rank
from search_engine.evaluate import metrics

def run(root, model, count=50, pool=20, k=10):
    if type(count) is not int or count<1 or not 1<=k<=pool:raise ValueError("invalid evaluation size")
    from sentence_transformers import CrossEncoder
    docs,cases=load(root,"test");ids=[d.id for d in docs]
    rng=np.random.default_rng(42)
    cases=[cases[i] for i in sorted(rng.choice(len(cases),min(count,len(cases)),replace=False))]
    lexical=BM25([d.full_text for d in docs])
    name,sep,revision=model.partition("@")
    cross=CrossEncoder(name,revision=revision if sep else None,device="cpu")
    rows={"bm25":[],"cross_encoder":[]}; times={key:[] for key in rows}
    for c in cases:
        q=c["query"]; start=time.perf_counter()
        candidates=rank(lexical.score(q),range(len(docs)),ids,pool)
        base_time=(time.perf_counter()-start)*1000
        times["bm25"].append(base_time)
        start=time.perf_counter()
        scores=cross.predict([(q,docs[i].full_text) for i in candidates],show_progress_bar=False) if candidates else []
        reranked=sorted(zip(scores,candidates),key=lambda t:(-float(t[0]),ids[t[1]]))
        times["cross_encoder"].append(base_time+(time.perf_counter()-start)*1000)
        rows["bm25"].append(metrics([ids[i] for i in candidates[:k]],c["relevance"],k))
        rows["cross_encoder"].append(metrics([ids[i] for _,i in reranked[:k]],c["relevance"],k))
    result={"dataset":"BEIR SciFact test subset","fingerprints":fingerprint(root),"model":model,"seed":42,"query_ids":[c["id"] for c in cases],"pool":pool,"k":k,"methods":{}}
    for key,data in rows.items():
        result["methods"][key]={m:float(np.mean([r[m] for r in data])) for m in data[0]}
        result["methods"][key]["p95_ms"]=float(np.percentile(times[key],95))
    diff=np.array([b["ndcg"]-a["ndcg"] for a,b in zip(rows["bm25"],rows["cross_encoder"])])
    samples=diff[rng.integers(0,len(diff),size=(1000,len(diff)))].mean(axis=1)
    result["paired_ndcg_delta_95ci"]=np.quantile(samples,[.025,.975]).tolist()
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",default="data/external/scifact");p.add_argument("--model",default="cross-encoder/ms-marco-MiniLM-L-6-v2@233902d25c440f23af6f7d6e94d2946bac0bee0a");p.add_argument("--count",type=int,default=50)
    a=p.parse_args();report=run(a.root,a.model,a.count);Path("results/rerank.json").write_text(json.dumps(report,indent=2)+"\n");print(json.dumps(report,indent=2))
