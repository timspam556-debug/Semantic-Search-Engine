"""Compare HNSW approximate retrieval with exact FAISS on fixed LSA vectors."""
import json
from pathlib import Path
import time
import numpy as np
from search_engine.beir import load
from search_engine.retrieval import LatentEncoder
from sklearn.preprocessing import normalize

def run(root="data/external/scifact",k=10):
    import faiss
    faiss.omp_set_num_threads(1)
    docs,cases=load(root,"test")
    if type(k) is not int or not 1<=k<=len(docs):raise ValueError("invalid k")
    encoder=LatentEncoder([d.full_text for d in docs])
    x=np.ascontiguousarray(encoder.vectors,dtype=np.float32)
    q=np.ascontiguousarray(normalize(encoder.svd.transform(encoder.vectorizer.transform([c["query"] for c in cases]))),dtype=np.float32)
    exact=faiss.IndexFlatIP(x.shape[1]);exact.add(x)
    _,truth=exact.search(q,k)
    index=faiss.IndexHNSWFlat(x.shape[1],16,faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction=100
    index.add(x)
    Path("artifacts").mkdir(exist_ok=True)
    faiss.write_index(index,"artifacts/scifact-hnsw.faiss")
    index=faiss.read_index("artifacts/scifact-hnsw.faiss")
    report={"vectors":len(x),"dimensions":x.shape[1],"queries":len(q),"k":k,"backend":"LSA","threads":1,"methods":{}}
    for name,idx,ef in [("exact",exact,None),*[("hnsw_"+str(v),index,v) for v in (16,32,64,128)]]:
        if ef is not None:idx.hnsw.efSearch=ef
        times=[];recalls=[]
        for i,row in enumerate(q):
            start=time.perf_counter();_,found=idx.search(row[None,:],k);times.append((time.perf_counter()-start)*1000)
            recalls.append(len(set(found[0])&set(truth[i]))/k)
        report["methods"][name]={"recall_vs_exact":float(np.mean(recalls)),"p95_ms":float(np.percentile(times,95))}
    return report
if __name__=="__main__":
    report=run();Path("results/ann.json").write_text(json.dumps(report,indent=2)+"\n");print(json.dumps(report,indent=2))
