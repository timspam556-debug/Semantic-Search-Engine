# Semantic Search Engine

Hybrid document retrieval with reproducible ranking evaluation, metadata filtering and a local HTTP API.

**Status: initial working baseline.** The offline baseline is validated; optional neural dependencies and external benchmark results are not yet validated.

## Architecture
```mermaid
flowchart LR
 Q[Query] --> B[BM25]
 Q --> D[LSA / neural embeddings]
 B --> F[Reciprocal rank fusion]
 D --> F
 F --> R[Optional cross-encoder]
 R --> O[Ranked results]
```

Metadata filters apply before candidate selection. The offline dense baseline uses TF-IDF and truncated SVD, not a pretrained transformer. The optional neural backend uses Sentence Transformers and exact FAISS inner-product search; it is not an approximate-nearest-neighbor performance benchmark.

## Run locally

Python 3.12:

```sh
pip install -r requirements.txt
python -m unittest discover -s tests
python -m search_engine.evaluate
python -m search_engine.api
```

In a separate terminal:

```sh
curl 'http://127.0.0.1:8080/search?q=card%20fraud&mode=hybrid&k=5&category=security'
```

Supported modes: bm25, dense, hybrid. The API is a localhost demo.

## Evaluation

The versioned demo contains 24 original synthetic documents and 16 manually specified graded queries. It is a smoke benchmark, not an independent real-world quality estimate.

| Method | NDCG@5 | Recall@5 | MRR@5 |
|---|---:|---:|---:|
| BM25 | .481 | .500 | .497 |
| LSA dense | .441 | .469 | .469 |
| RRF hybrid | .479 | .500 | .494 |

Hybrid retrieval did not improve NDCG on this tiny benchmark. Results are in `results/demo.json`.

Optional neural experiment (requires model downloads and additional packages):

```sh
pip install -r requirements-neural.txt
python -m search_engine.evaluate --neural-model sentence-transformers/all-MiniLM-L6-v2 --reranker-model cross-encoder/ms-marco-MiniLM-L-6-v2 --output results/neural.json
```

## Next milestones

- Public retrieval benchmark with fixed train/dev/test splits and graded judgments.
- Validate the pretrained neural backend and compare reranker ablations.
- Learning-to-rank trained only on development data; report held-out evaluation.
- Approximate FAISS search, index persistence, latency/recall trade-offs and SQL metadata.
- Docker integration and reproducible performance reports.
