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
        url=urlsplit(self.path)
        if url.path=="/health":
            return self.reply(200,{"healthy":True})
        if url.path!="/search":
            return self.reply(404,{"error":"not found"})
        try:
            p=parse_qs(url.query)
            result=self.server.engine.search(p.get("q",[""])[0],int(p.get("k",["5"])[0]),p.get("mode",["hybrid"])[0],p.get("category",[None])[0],pool=100)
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
    a=parser.parse_args()
    if a.beir_root:
        from search_engine.beir import load
        docs,_=load(a.beir_root,"train")
    else:
        docs=load_corpus(a.corpus)
    engine=SearchEngine(docs,a.neural_model,a.reranker_model)
    server=HTTPServer((os.getenv("HOST","127.0.0.1"),int(os.getenv("PORT","8080"))),Handler)
    server.engine=engine
    server.serve_forever()
