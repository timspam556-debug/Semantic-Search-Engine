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

def benchmark(root, neural=None, reranker=None, k=10, exclude_overlap=False):
    if type(k) is not int or not 1<=k<=50:raise ValueError("k must be 1–50")
    docs,train=load(root,"train"); _,test=load(root,"test")
    if {c["id"] for c in train}&{c["id"] for c in test}:
        raise ValueError("train/test overlap")
    train_text={c["query"].casefold().strip() for c in train}
    overlap=[c["id"] for c in test if c["query"].casefold().strip() in train_text]
    if exclude_overlap:
        test=[c for c in test if c["id"] not in overlap]
    engine=SearchEngine(docs,neural)
    ltr=PairwiseRanker(engine).fit(train)
    methods={m:lambda q,m=m:[r["id"] for r in engine.search(q,k,m)] for m in ("bm25","dense","hybrid")}
    methods["hybrid_pool50"]=lambda q:[r["id"] for r in engine.search(q,k,"hybrid",pool=50)]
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
    report["overlap_audit"]={"normalized_exact_duplicate_test_ids":overlap,"excluded":exclude_overlap}
    per_query={}
    nonoverlap={}
    report["candidate_pool"]={"bm25":100,"dense":100,"hybrid":100,"hybrid_pool50":50,"pairwise_ltr":50}
    for name,search in methods.items():
        samples=[];latency=[]
        for c in test:
            start=time.perf_counter(); ids=search(c["query"]);latency.append((time.perf_counter()-start)*1000)
            samples.append(metrics(ids,c["relevance"],k))
        per_query[name]=np.array([r["ndcg"] for r in samples])
        clean_rows=[r for c,r in zip(test,samples) if c["id"] not in overlap]
        if clean_rows:
            nonoverlap[name]={key:float(np.mean([r[key] for r in clean_rows])) for key in clean_rows[0]}
        report["methods"][name]={key:float(np.mean([r[key] for r in samples])) for key in samples[0]}
        report["methods"][name]["p95_ms"]=float(np.percentile(latency,95))
        print(name,report["methods"][name],flush=True)
    rng=np.random.default_rng(42)
    delta=per_query["pairwise_ltr"]-per_query["hybrid_pool50"]
    report["paired_ltr_vs_matched_rrf_ndcg_95ci"]=np.quantile(delta[rng.integers(0,len(delta),size=(2000,len(delta)))].mean(axis=1),[.025,.975]).tolist()
    report["nonoverlapping_metrics"]=nonoverlap
    return report

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",default="data/external/scifact");p.add_argument("--neural");p.add_argument("--reranker");p.add_argument("--output",default="results/scifact.json");p.add_argument("--exclude-overlap",action="store_true")
    a=p.parse_args();r=benchmark(a.root,a.neural,a.reranker,exclude_overlap=a.exclude_overlap);Path(a.output).write_text(json.dumps(r,indent=2)+"\n")
