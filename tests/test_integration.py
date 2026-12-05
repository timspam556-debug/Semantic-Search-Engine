import json
import threading
import unittest
from http.server import HTTPServer
from urllib.request import urlopen
from tempfile import TemporaryDirectory
from pathlib import Path
from search_engine.beir import load
from search_engine.evaluate import metrics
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
        self.assertTrue(all(r["category"]=="security" for r in ranker.results("card fraud",5,"security")))
        self.assertEqual(ranker.results("card fraud",5,"unknown"),[])
        with self.assertRaises(ValueError):ranker.results("card",51)
        with self.assertRaises(ValueError):ranker.fit([cases[0],cases[0]])

    def test_http(self):
        server=HTTPServer(("127.0.0.1",0),Handler);server.engine=self.engine
        cases=[dict(id=str(i),**c) for i,c in enumerate(load_queries("data/demo_queries.json"))]
        server.ranker=PairwiseRanker(self.engine).fit(cases[:8])
        thread=threading.Thread(target=server.serve_forever);thread.start()
        url=f"http://127.0.0.1:{server.server_port}"
        try:
            with urlopen(url+"/health") as response:self.assertTrue(json.load(response)["healthy"])
            with urlopen(url+"/search?q=phishing&k=1&mode=bm25") as response:self.assertEqual(json.load(response)["results"][0]["id"],"phishing")
            with urlopen(url+"/search?q=card&k=1&mode=ltr") as response:self.assertTrue(json.load(response)["results"])
            for query in ("q=phishing&k=999","q=one&q=two","q=one&unknown=1","q=one&k=","q=one&mode=ltr&k=51"):
                with self.assertRaises(HTTPError) as error:urlopen(url+"/search?"+query)
                self.assertEqual(error.exception.code,400)
        finally:
            server.shutdown();thread.join();server.server_close()


    def test_invalid_metrics(self):
        for grades,k in (({"a":-1},1),({"a":1},0),({"a":0},1)):
            with self.assertRaises(ValueError):metrics(["a"],grades,k)

    def test_duplicate_qrels(self):
        with TemporaryDirectory() as folder:
            root=Path(folder);(root/"qrels").mkdir()
            (root/"corpus.jsonl").write_text('{"_id":"a","text":"alpha"}\n')
            (root/"queries.jsonl").write_text('{"_id":"q","text":"alpha"}\n')
            (root/"qrels/train.tsv").write_text("query-id\tcorpus-id\tscore\nq\ta\t1\nq\ta\t1\n")
            with self.assertRaises(ValueError):load(root,"train")
