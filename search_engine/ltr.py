"""Pairwise learning to rank, using only labeled training queries."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from search_engine.retrieval import rank, rrf, tokenize

class PairwiseRanker:
    def __init__(self,engine,pool=50):
        self.engine=engine; self.pool=pool
        self.scaler=StandardScaler(); self.model=LogisticRegression(random_state=42,max_iter=1000,fit_intercept=False)
        self.train_ids=set()

    def candidates(self,query,category=None):
        e=self.engine; allowed=e.metadata.allowed(category); b=e.lexical.score(query); d=e.dense.score(query)
        fused=rrf([rank(b,allowed,e.ids,self.pool),rank(d,allowed,e.ids,self.pool)])
        ids=sorted(fused,key=lambda i:(-fused[i],e.ids[i]))[:self.pool]
        qt=set(tokenize(query))
        x=np.array([[np.log1p(b[i]),d[i],fused[i],len(qt&set(tokenize(e.docs[i].title)))/max(1,len(qt)),len(qt&set(tokenize(e.docs[i].text)))/max(1,len(qt))] for i in ids],dtype=float).reshape(-1,5)
        return ids,x

    def fit(self,cases):
        pairs=[]
        train_ids=set()
        for c in cases:
            if c["id"] in train_ids:
                raise ValueError("duplicate training query ID")
            train_ids.add(c["id"])
            ids,x=self.candidates(c["query"]); grades=[c["relevance"].get(self.engine.ids[i],0) for i in ids]
            for i,g in enumerate(grades):
                if g<=0: continue
                for j,h in enumerate(grades):
                    if g>h:
                        pairs.append(x[i]-x[j])
        if not pairs: raise ValueError("no training pairs")
        p=np.asarray(pairs); self.scaler.fit(np.vstack([p,-p]))
        self.model.fit(self.scaler.transform(np.vstack([p,-p])),np.r_[np.ones(len(p)),np.zeros(len(p))])
        self.train_ids=train_ids
        return self

    def results(self,query,k=10,category=None):
        if not isinstance(query,str) or not query.strip() or len(query)>1000:
            raise ValueError("invalid query")
        if type(k) is not int or not 1<=k<=self.pool:
            raise ValueError("k must not exceed LTR candidate pool")
        if category is not None and (not isinstance(category,str) or len(category)>200):
            raise ValueError("invalid category")
        if not self.train_ids:
            raise ValueError("ranker is not fitted")
        ids,x=self.candidates(query,category)
        if not ids:return []
        scores=self.model.decision_function(self.scaler.transform(x))
        order=sorted(range(len(ids)),key=lambda i:(-scores[i],self.engine.ids[ids[i]]))[:k]
        return [{"id":self.engine.docs[ids[i]].id,"title":self.engine.docs[ids[i]].title,
                 "category":self.engine.docs[ids[i]].category,"score":float(scores[i])} for i in order]

    def search(self,query,k=10):
        return [r["id"] for r in self.results(query,k)]
