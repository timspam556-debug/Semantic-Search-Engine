"""Local JSON HTTP API for the demo corpus."""
import json
import argparse
import os
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlsplit
from search_engine.data import load_corpus
from search_engine.retrieval import SearchEngine

class Handler(BaseHTTPRequestHandler):
    def setup(self):
        self.request.settimeout(10)
        super().setup()
    def do_GET(self):
        try:
            url=urlsplit(self.path)
        except ValueError:
            return self.reply(400,{"error":"invalid URL"})
        if url.path=="/health":
            return self.reply(200,{"healthy":True})
        if url.path!="/search":
            return self.reply(404,{"error":"not found"})
        try:
            if len(url.query)>8192:
                raise ValueError("query string too long")
            p=parse_qs(url.query,keep_blank_values=True,max_num_fields=4)
            if not set(p)<={"q","k","mode","category"} or any(len(v)!=1 for v in p.values()):
                raise ValueError("unknown or repeated parameter")
            q=p.get("q",[""])[0]; k=int(p.get("k",["5"])[0])
            mode=p.get("mode",["hybrid"])[0]; category=p.get("category",[None])[0]
            if mode=="ltr":
                ranker=getattr(self.server,"ranker",None)
                if ranker is None:raise ValueError("LTR unavailable")
                result=ranker.results(q,k,category)
            else:
                result=self.server.engine.search(q,k,mode,category,pool=100)
        except ValueError:
            return self.reply(400,{"error":"invalid search parameters"})
        self.reply(200,{"results":result})

    def reply(self,status,value):
        body=json.dumps(value,allow_nan=False).encode()
        self.send_response(status); self.send_header("Content-Type","application/json"); self.send_header("Content-Length",str(len(body))); self.end_headers();self.wfile.write(body)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--corpus",default="data/demo_corpus.jsonl")
    parser.add_argument("--beir-root")
    parser.add_argument("--neural-model")
    parser.add_argument("--reranker-model")
    parser.add_argument("--train-ltr",action="store_true",help="fit from BEIR train labels on startup")
    a=parser.parse_args()
    if a.train_ltr and not a.beir_root:parser.error("--train-ltr requires --beir-root")
    if a.train_ltr and a.reranker_model:parser.error("choose LTR or cross-encoder for separate ranking paths")
    if a.beir_root:
        from search_engine.beir import load
        docs,train=load(a.beir_root,"train")
    else:
        docs=load_corpus(a.corpus)
    engine=SearchEngine(docs,a.neural_model,a.reranker_model)
    server=HTTPServer((os.getenv("HOST","127.0.0.1"),int(os.getenv("PORT","8080"))),Handler)
    server.engine=engine
    if a.train_ltr:
        from search_engine.ltr import PairwiseRanker
        server.ranker=PairwiseRanker(engine).fit(train)
    server.serve_forever()
