import unittest
from search_engine.data import load_corpus
from search_engine.retrieval import BM25, SearchEngine, rrf
from search_engine.evaluate import metrics

class SearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine=SearchEngine(load_corpus("data/demo_corpus.jsonl"))
    def test_bm25(self):
        self.assertGreater(BM25(["apple fruit","bank money"]).score("apple")[0],0)
    def test_exact(self):
        self.assertEqual(self.engine.search("phishing",1,"bm25")[0]["id"],"phishing")
    def test_filter(self):
        self.assertTrue(all(r["category"]=="security" for r in self.engine.search("card fraud",5,category="security")))
    def test_empty(self):
        self.assertEqual(self.engine.search("zzzzunknown",5,"bm25"),[])
    def test_rrf(self):
        self.assertGreater(rrf([[1,2],[2,3]])[2],rrf([[1,2],[2,3]])[1])
    def test_metrics(self):
        self.assertEqual(metrics(["a"],{"a":3},1),{"ndcg":1.,"recall":1.,"mrr":1.})
    def test_validation(self):
        for query in (""," "*2,"a"*1001):
            with self.assertRaises(ValueError): self.engine.search(query)
    def test_determinism(self):
        self.assertEqual(self.engine.search("card"),self.engine.search("card"))
