"""Local JSON HTTP API for the demo corpus."""
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlsplit
from search_engine.data import load_corpus
from search_engine.retrieval import SearchEngine

class Handler(BaseHTTPRequestHandler):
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
    server=HTTPServer(("127.0.0.1",8080),Handler)
    server.engine=SearchEngine(load_corpus("data/demo_corpus.jsonl"))
    server.serve_forever()
