"""Bound non-overlapping-query means from official full-test aggregate scores."""
import json
from pathlib import Path
from search_engine.beir import load

def audit(root="data/external/scifact"):
    _,train=load(root,"train"); _,test=load(root,"test")
    train_text={c["query"].casefold().strip() for c in train}
    matching=[c["id"] for c in test if c["query"].casefold().strip() in train_text]
    n=len(test); d=len(matching)
    if n<=d:raise ValueError("no non-overlapping test queries")
    report={"official_test_queries":n,"overlapping_test_ids":matching,"nonoverlapping_queries":n-d,"bounds":{}}
    for file in ("scifact.json","scifact-neural.json"):
        data=json.loads((Path("results")/file).read_text())
        if data["test_queries"]!=n:raise ValueError("expected official full-test report")
        report["bounds"][file]={}
        for method,values in data["methods"].items():
            report["bounds"][file][method]={metric:[max(0.,(n*mean-d)/(n-d)),min(1.,n*mean/(n-d))] for metric,mean in values.items() if metric in ("ndcg","recall","mrr")}
    return report

if __name__=="__main__":
    result=audit();Path("results/overlap.json").write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result,indent=2))
