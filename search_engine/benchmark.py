"""Fixed split retrieval and LTR comparison on public BEIR SciFact."""
import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import sklearn

from search_engine.beir import fingerprint, load
from search_engine.evaluate import metrics
from search_engine.ltr import PairwiseRanker
from search_engine.retrieval import SearchEngine


def prepare_split(root, exclude_overlap=False):
    docs, train = load(root, "train")
    _, test = load(root, "test")
    if {case["id"] for case in train} & {case["id"] for case in test}:
        raise ValueError("train/test overlap")
    train_text = {case["query"].casefold().strip() for case in train}
    overlap = [case["id"] for case in test if case["query"].casefold().strip() in train_text]
    if exclude_overlap:
        excluded = set(overlap)
        test = [case for case in test if case["id"] not in excluded]
    if not test:
        raise ValueError("no test queries remain")
    return docs, train, test, overlap


def paired_interval(delta, seed=42, draws=2000):
    values = np.asarray(delta, dtype=float)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        raise ValueError("expected finite paired observations")
    if draws < 1:
        raise ValueError("draws must be positive")
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(draws, len(values)))].mean(axis=1)
    return np.quantile(means, [.025, .975]).tolist()


def make_methods(docs, train, neural, reranker, k):
    engine = SearchEngine(docs, neural)
    ltr = PairwiseRanker(engine).fit(train)
    methods = {
        mode: lambda query, mode=mode: [row["id"] for row in engine.search(query, k, mode)]
        for mode in ("bm25", "dense", "hybrid")
    }
    methods["hybrid_pool50"] = lambda query: [row["id"] for row in engine.search(query, k, "hybrid", pool=50)]
    methods["pairwise_ltr"] = lambda query: ltr.search(query, k)
    if reranker:
        from sentence_transformers import CrossEncoder

        name, separator, revision = reranker.partition("@")
        model = CrossEncoder(name, revision=revision if separator else None, device="cpu")
        records = {doc.id: doc for doc in docs}

        def cross(query):
            candidates = engine.search(query, 50, "hybrid")
            scores = model.predict([(query, records[row["id"]].full_text) for row in candidates]) if candidates else []
            ordered = sorted(zip(scores, candidates), key=lambda pair: (-float(pair[0]), pair[1]["id"]))
            return [row["id"] for _, row in ordered[:k]]

        methods["cross_encoder"] = cross
    return methods


def aggregate(samples):
    return {key: float(np.mean([row[key] for row in samples])) for key in samples[0]}


def benchmark(root, neural=None, reranker=None, k=10, exclude_overlap=False, include_per_query=False):
    if type(k) is not int or not 1 <= k <= 50:
        raise ValueError("k must be 1–50")
    docs, train, test, overlap = prepare_split(root, exclude_overlap)
    report = {
        "dataset": "BEIR SciFact", "fingerprints": fingerprint(root), "corpus_size": len(docs),
        "train_queries": len(train), "test_queries": len(test), "k": k,
        "dense_backend": neural or "TF-IDF + LSA", "reranker": reranker, "methods": {},
        "overlap_audit": {"normalized_exact_duplicate_test_ids": overlap, "excluded": exclude_overlap},
        "candidate_pool": {"bm25": 100, "dense": 100, "hybrid": 100, "hybrid_pool50": 50, "pairwise_ltr": 50},
    }
    methods = make_methods(docs, train, neural, reranker, k)
    per_query = {}
    nonoverlap = {}
    details = {case["id"]: {"methods": {}} for case in test} if include_per_query else {}
    for name, search in methods.items():
        samples, latency = [], []
        for case in test:
            start = time.perf_counter()
            ids = search(case["query"])
            latency.append((time.perf_counter() - start) * 1000)
            sample = metrics(ids, case["relevance"], k)
            samples.append(sample)
            if include_per_query:
                details[case["id"]]["methods"][name] = {"ranked_ids": ids, "grades": [case["relevance"].get(doc_id, 0) for doc_id in ids], **sample}
        per_query[name] = np.array([row["ndcg"] for row in samples])
        clean_rows = [row for case, row in zip(test, samples) if case["id"] not in overlap]
        if clean_rows:
            nonoverlap[name] = aggregate(clean_rows)
        report["methods"][name] = aggregate(samples)
        report["methods"][name]["p95_ms"] = float(np.percentile(latency, 95))
        print(name, report["methods"][name], flush=True)
    delta = per_query["pairwise_ltr"] - per_query["hybrid_pool50"]
    report["paired_ltr_vs_matched_rrf_ndcg_95ci"] = paired_interval(delta)
    report["nonoverlapping_metrics"] = nonoverlap
    if include_per_query:
        report["paired_analysis"] = {"mean_delta": float(delta.mean()), "seed": 42, "draws": 2000,
                                     "query_count": len(test), "per_query": details}
        report["runtime"] = {"python": platform.python_version(), "numpy": np.__version__,
                             "scikit_learn": sklearn.__version__, "machine": platform.machine()}
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="data/external/scifact")
    parser.add_argument("--neural")
    parser.add_argument("--reranker")
    parser.add_argument("--output", default="results/scifact.json")
    parser.add_argument("--exclude-overlap", action="store_true")
    parser.add_argument("--include-per-query", action="store_true")
    args = parser.parse_args()
    report = benchmark(args.root, args.neural, args.reranker, exclude_overlap=args.exclude_overlap,
                       include_per_query=args.include_per_query)
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
