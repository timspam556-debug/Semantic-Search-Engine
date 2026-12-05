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

    def candidates(self,query):
        e=self.engine; allowed=range(len(e.docs)); b=e.lexical.score(query); d=e.dense.score(query)
        fused=rrf([rank(b,allowed,e.ids,self.pool),rank(d,allowed,e.ids,self.pool)])
        ids=sorted(fused,key=lambda i:(-fused[i],e.ids[i]))[:self.pool]
        qt=set(tokenize(query))
        x=np.array([[np.log1p(b[i]),d[i],fused[i],len(qt&set(tokenize(e.docs[i].title)))/max(1,len(qt)),len(qt&set(tokenize(e.docs[i].text)))/max(1,len(qt))] for i in ids],dtype=float).reshape(-1,5)
        return ids,x

    def fit(self,cases):
        pairs=[]
        for c in cases:
            self.train_ids.add(c["id"])
            ids,x=self.candidates(c["query"]); grades=[c["relevance"].get(self.engine.ids[i],0) for i in ids]
            for i,g in enumerate(grades):
                if g<=0: continue
                for j,h in enumerate(grades):
                    if g>h:
                        pairs.append(x[i]-x[j])
        if not pairs: raise ValueError("no training pairs")
        p=np.asarray(pairs); self.scaler.fit(np.vstack([p,-p]))
        self.model.fit(self.scaler.transform(np.vstack([p,-p])),np.r_[np.ones(len(p)),np.zeros(len(p))])
        return self

    def search(self,query,k=10):
        ids,x=self.candidates(query)
        if not ids:return []
        scores=self.model.decision_function(self.scaler.transform(x))
        return [self.engine.ids[ids[i]] for i in sorted(range(len(ids)),key=lambda i:(-scores[i],self.engine.ids[ids[i]]))[:k]]
