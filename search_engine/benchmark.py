"""Fixed split retrieval and LTR comparison on public BEIR SciFact."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
from search_engine.beir import load,fingerprint
from search_engine.retrieval import SearchEngine
from search_engine.ltr import PairwiseRanker
from search_engine.evaluate import metrics

def benchmark(root, neural=None, reranker=None, k=10):
    docs,train=load(root,"train"); _,test=load(root,"test")
    if {c["id"] for c in train}&{c["id"] for c in test}:
        raise ValueError("train/test overlap")
    engine=SearchEngine(docs,neural)
    ltr=PairwiseRanker(engine).fit(train)
    methods={m:lambda q,m=m:[r["id"] for r in engine.search(q,k,m)] for m in ("bm25","dense","hybrid")}
    methods["pairwise_ltr"]=lambda q:ltr.search(q,k)
    if reranker:
        from sentence_transformers import CrossEncoder
        def cross(q):
            candidates=engine.search(q,50,"hybrid")
            records={d.id:d for d in docs}
            scores=cross_model.predict([(q,records[r["id"]].full_text) for r in candidates]) if candidates else []
            return [r["id"] for _,r in sorted(zip(scores,candidates),key=lambda x:(-float(x[0]),x[1]["id"]))[:k]]
        name, separator, revision=reranker.partition("@")
        cross_model=CrossEncoder(name,revision=revision if separator else None,device="cpu");methods["cross_encoder"]=cross
    report={"dataset":"BEIR SciFact","fingerprints":fingerprint(root),"corpus_size":len(docs),"train_queries":len(train),"test_queries":len(test),"k":k,"dense_backend":neural or "TF-IDF + LSA","reranker":reranker,"methods":{}}
    for name,search in methods.items():
        samples=[];latency=[]
        for c in test:
            start=time.perf_counter(); ids=search(c["query"]);latency.append((time.perf_counter()-start)*1000)
            samples.append(metrics(ids,c["relevance"],k))
        report["methods"][name]={key:float(np.mean([r[key] for r in samples])) for key in samples[0]}
        report["methods"][name]["p95_ms"]=float(np.percentile(latency,95))
        print(name,report["methods"][name],flush=True)
    return report

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",default="data/external/scifact");p.add_argument("--neural");p.add_argument("--reranker");p.add_argument("--output",default="results/scifact.json")
    a=p.parse_args();r=benchmark(a.root,a.neural,a.reranker);Path(a.output).write_text(json.dumps(r,indent=2)+"\n")
