"""Evaluate fixed retrieval methods on graded relevance labels."""
import argparse
import json
import math
import time
from pathlib import Path
import numpy as np
from search_engine.data import load_corpus, load_queries
from search_engine.retrieval import SearchEngine

def metrics(ranked, relevant, k):
    if type(k) is not int or k<1 or any(type(g) is not int or g<0 for g in relevant.values()):
        raise ValueError("invalid cutoff or relevance grades")
    ranked = list(dict.fromkeys(ranked))[:k]
    positive = {d for d,g in relevant.items() if g>0}
    if not positive:
        raise ValueError("query must have positive relevance")
    dcg = sum((2**relevant.get(d,0)-1)/math.log2(i+2) for i,d in enumerate(ranked))
    ideal = sum((2**g-1)/math.log2(i+2) for i,g in enumerate(sorted(relevant.values(),reverse=True)[:k]))
    return {"ndcg":dcg/ideal,"recall":len(set(ranked)&positive)/len(positive),
            "mrr":next((1/(i+1) for i,d in enumerate(ranked) if d in positive),0.)}

def run(corpus, queries, k=5, neural_model=None, reranker_model=None):
    engine=SearchEngine(load_corpus(corpus),neural_model,reranker_model)
    cases=load_queries(queries)
    if not cases: raise ValueError("no queries")
    result={"corpus_size":len(engine.docs),"queries":len(cases),"k":k,"dense_backend":neural_model or "TF-IDF + LSA","reranker":reranker_model,"methods":{}}
    for mode in ("bm25","dense","hybrid"):
        rows=[]; times=[]
        for case in cases:
            start=time.perf_counter()
            ranked=engine.search(case["query"],k,mode,category=case.get("category"))
            times.append((time.perf_counter()-start)*1000)
            rows.append(metrics([r["id"] for r in ranked],case["relevance"],k))
        result["methods"][mode]={key:float(np.mean([r[key] for r in rows])) for key in rows[0]}
        result["methods"][mode]["p95_ms"]=float(np.percentile(times,95))
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--corpus",default="data/demo_corpus.jsonl");p.add_argument("--queries",default="data/demo_queries.json");p.add_argument("--neural-model");p.add_argument("--reranker-model");p.add_argument("--output",default="results/demo.json");p.add_argument("--k",type=int,default=5)
    a=p.parse_args(); report=run(a.corpus,a.queries,a.k,a.neural_model,a.reranker_model)
    Path(a.output).parent.mkdir(parents=True,exist_ok=True)
    Path(a.output).write_text(json.dumps(report,indent=2)+"\n");print(json.dumps(report,indent=2))
