"""Deterministic lexical, latent semantic and hybrid retrieval."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import math
import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from search_engine.metadata import MetadataIndex

TOKEN = re.compile(r"[^\W_]+", re.UNICODE)

def tokenize(text):
    return TOKEN.findall(text.casefold())

@dataclass(frozen=True)
class Document:
    id: str
    title: str
    text: str
    category: str

    @property
    def full_text(self):
        return self.title + " " + self.text

class BM25:
    def __init__(self, texts, k1=1.5, b=.75):
        self.k1, self.b = k1, b
        tokens = [tokenize(t) for t in texts]
        self.lengths = np.array([len(t) for t in tokens])
        self.avg = max(float(self.lengths.mean()), 1.)
        self.postings = defaultdict(list)
        for i, doc in enumerate(tokens):
            for term, freq in Counter(doc).items():
                self.postings[term].append((i, freq))
        self.n = len(texts)

    def score(self, query):
        scores = np.zeros(self.n)
        for term in sorted(set(tokenize(query))):
            postings = self.postings.get(term, [])
            idf = math.log1p((self.n-len(postings)+.5)/(len(postings)+.5))
            for i, freq in postings:
                scores[i] += idf*freq*(self.k1+1)/(freq+self.k1*(1-self.b+self.b*self.lengths[i]/self.avg))
        return scores

class LatentEncoder:
    """Offline LSA baseline, not a pretrained neural network."""
    def __init__(self, texts, dimensions=64):
        self.vectorizer = TfidfVectorizer(tokenizer=tokenize, token_pattern=None, sublinear_tf=True)
        matrix = self.vectorizer.fit_transform(texts)
        n = min(dimensions, matrix.shape[0]-1, matrix.shape[1]-1)
        if n < 1:
            raise ValueError("at least two documents and two terms required")
        self.svd = TruncatedSVD(n_components=n, random_state=42)
        self.vectors = normalize(self.svd.fit_transform(matrix))

    def score(self, query):
        matrix = self.vectorizer.transform([query])
        if matrix.nnz == 0:
            return np.zeros(len(self.vectors))
        q = normalize(self.svd.transform(matrix))[0]
        return self.vectors @ q

class NeuralEncoder:
    """Optional pretrained embeddings and exact FAISS inner-product retrieval."""
    def __init__(self, texts, model_name):
        import faiss
        from sentence_transformers import SentenceTransformer
        name, separator, revision = model_name.partition("@")
        self.model = SentenceTransformer(name, revision=revision if separator else None, device="cpu")
        self.vectors = np.asarray(self.model.encode(texts, normalize_embeddings=True), dtype=np.float32)
        self.index = faiss.IndexFlatIP(self.vectors.shape[1])
        self.index.add(self.vectors)

    def score(self, query):
        q = np.asarray(self.model.encode([query], normalize_embeddings=True), dtype=np.float32)
        scores, indices = self.index.search(q, len(self.vectors))
        output = np.zeros(len(self.vectors))
        output[indices[0]] = scores[0]
        return output

def rank(scores, allowed, ids, limit):
    return sorted((i for i in allowed if scores[i] > 0), key=lambda i: (-scores[i], ids[i]))[:limit]

def rrf(lists, constant=60):
    scores = defaultdict(float)
    for ranking in lists:
        for pos, item in enumerate(ranking, 1):
            scores[item] += 1/(constant+pos)
    return scores

class SearchEngine:
    def __init__(self, docs, neural_model=None, reranker_model=None):
        self.docs = tuple(docs)
        self.ids = [d.id for d in self.docs]
        if not self.docs or any(not isinstance(d.id,str) or not d.id or not all(isinstance(v,str) for v in (d.title,d.text,d.category)) for d in self.docs) or len(set(self.ids)) != len(self.docs):
            raise ValueError("documents must have unique IDs")
        self.metadata = MetadataIndex(self.docs)
        texts = [d.full_text for d in self.docs]
        self.lexical = BM25(texts)
        self.dense = NeuralEncoder(texts, neural_model) if neural_model else LatentEncoder(texts)
        self.reranker = None
        if reranker_model:
            from sentence_transformers import CrossEncoder
            name, separator, revision = reranker_model.partition("@")
            self.reranker = CrossEncoder(name, revision=revision if separator else None, device="cpu")

    def search(self, query, k=10, mode="hybrid", category=None, pool=100):
        if not isinstance(query, str) or not query.strip() or len(query)>1000:
            raise ValueError("query must contain 1–1000 characters")
        if type(k) is not int or not 1<=k<=100 or type(pool) is not int or not k<=pool<=1000:
            raise ValueError("invalid result count")
        if category is not None and (not isinstance(category,str) or len(category)>200):
            raise ValueError("invalid category")
        if mode not in {"bm25", "dense", "hybrid"}:
            raise ValueError("unknown retrieval mode")
        allowed = self.metadata.allowed(category)
        if not allowed:
            return []
        lists = []
        for name, encoder in (("bm25",self.lexical),("dense",self.dense)):
            if mode in (name,"hybrid"):
                scores = encoder.score(query)
                lists.append(rank(scores,allowed,self.ids,pool))
        if mode == "hybrid":
            fused = rrf(lists)
            chosen = sorted(fused,key=lambda i:(-fused[i],self.ids[i]))[:pool if self.reranker else k]
            scores = fused
            if self.reranker and chosen:
                values = self.reranker.predict([(query,self.docs[i].full_text) for i in chosen])
                scores = dict(zip(chosen, map(float,values)))
                chosen = sorted(chosen,key=lambda i:(-scores[i],self.ids[i]))[:k]
        else:
            chosen = lists[0][:k]
        return [{"id":self.docs[i].id,"title":self.docs[i].title,"category":self.docs[i].category,"score":float(scores[i])} for i in chosen]
