import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from search_engine.benchmark import benchmark, paired_interval, prepare_split


class BenchmarkTests(unittest.TestCase):
    def fixture(self, root):
        docs = [json.loads(line) for line in Path('data/demo_corpus.jsonl').read_text().splitlines()]
        queries = json.loads(Path('data/demo_queries.json').read_text())
        (root / 'qrels').mkdir()
        (root / 'corpus.jsonl').write_text(''.join(json.dumps(dict(doc, _id=doc['id']))+'\n' for doc in docs))
        rows = [dict(_id=str(i), text=q['query']) for i,q in enumerate(queries)]
        rows.append(dict(_id='duplicate', text=queries[0]['query'].upper()+' '))
        (root / 'queries.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
        for split, indices in [('train',range(8)),('test',range(8,len(queries)))]:
            lines = ['query-id\tcorpus-id\tscore']
            for i in indices:
                lines.extend(f'{i}\t{doc}\t{grade}' for doc,grade in queries[i]['relevance'].items())
            if split == 'test':
                lines.extend(f'duplicate\t{doc}\t{grade}' for doc,grade in queries[0]['relevance'].items())
            (root/'qrels'/f'{split}.tsv').write_text('\n'.join(lines)+'\n')

    def test_clean_split_and_details(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            self.fixture(root)
            _, train, test, overlap = prepare_split(root, True)
            self.assertEqual(len(train),8)
            self.assertEqual(overlap,['duplicate'])
            self.assertNotIn('duplicate',{query['id'] for query in test})
            base = benchmark(root, exclude_overlap=True)
            detail = benchmark(root, exclude_overlap=True, include_per_query=True)
            self.assertEqual(set(detail) - {'paired_analysis','runtime'},set(base))
            for name in base['methods']:
                for key in ('ndcg','recall','mrr'):
                    self.assertEqual(base['methods'][name][key],detail['methods'][name][key])
            pairs = detail['paired_analysis']['per_query']
            self.assertEqual(set(pairs),{query['id'] for query in test})
            delta = [p['methods']['pairwise_ltr']['ndcg']-p['methods']['hybrid_pool50']['ndcg'] for p in pairs.values()]
            self.assertEqual(paired_interval(delta),detail['paired_ltr_vs_matched_rrf_ndcg_95ci'])

    def test_paired_constant_and_empty(self):
        self.assertEqual(paired_interval([0.25]*4),[0.25,0.25])
        with self.assertRaises(ValueError):
            paired_interval([])
