import json
import threading
import unittest
from http.server import HTTPServer
from urllib.request import urlopen
from urllib.error import HTTPError
from search_engine.api import Handler
from search_engine.data import load_corpus,load_queries
from search_engine.retrieval import SearchEngine
from search_engine.ltr import PairwiseRanker

class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine=SearchEngine(load_corpus("data/demo_corpus.jsonl"))

    def test_sql_filter(self):
        self.assertEqual(self.engine.search("card",category="' OR 1=1 --"),[])
        self.assertEqual(self.engine.search("no known words zzzxxx",mode="dense"),[])

    def test_ltr_training(self):
        cases=[dict(id=str(i),**c) for i,c in enumerate(load_queries("data/demo_queries.json"))]
        ranker=PairwiseRanker(self.engine).fit(cases[:8])
        self.assertEqual(ranker.train_ids,{str(i) for i in range(8)})
        self.assertTrue(ranker.search("card fraud",5))
        self.assertLessEqual(len(ranker.search("card fraud",5)),5)

    def test_http(self):
        server=HTTPServer(("127.0.0.1",0),Handler);server.engine=self.engine
        thread=threading.Thread(target=server.serve_forever);thread.start()
        url=f"http://127.0.0.1:{server.server_port}"
        try:
            with urlopen(url+"/health") as response:self.assertTrue(json.load(response)["healthy"])
            with urlopen(url+"/search?q=phishing&k=1&mode=bm25") as response:self.assertEqual(json.load(response)["results"][0]["id"],"phishing")
            with self.assertRaises(HTTPError):urlopen(url+"/search?q=phishing&k=999")
        finally:
            server.shutdown();thread.join();server.server_close()
