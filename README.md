<p align="center"><img src="docs/assets/banner.svg" alt="Semantic Search Engine" width="100%"></p>

# Semantic Search Engine

**An experimental information-retrieval system** with lexical retrieval, pretrained dense embeddings, hybrid rank fusion, neural reranking, supervised learning to rank, SQL metadata filters and reproducible evaluation.

[![CI](https://github.com/timspam556-debug/Semantic-Search-Engine/actions/workflows/ci.yml/badge.svg)](https://github.com/timspam556-debug/Semantic-Search-Engine/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python)
![FAISS](https://img.shields.io/badge/FAISS-vector%20search-137F83)
![PyTorch](https://img.shields.io/badge/PyTorch-CPU-EE4C2C?logo=pytorch)
![Docker](https://img.shields.io/badge/Docker-demo-2496ED?logo=docker)
![MIT](https://img.shields.io/badge/License-MIT-22C55E)

| Public corpus | Training queries | Test queries |
|---:|---:|---:|
| 5,183 | 809 | 300 |

**Best observed full-test result:** NDCG@10 0.711, Recall@10 0.832 using MiniLM + pairwise LTR.

[Benchmark dashboard](docs/dashboard.html) · [Architecture](docs/architecture.md) · [API reference](docs/api.md)

## Architecture

```mermaid
flowchart TD
 Q[Query] --> M[SQLite category filter]
 M --> B[BM25 inverted index]
 M --> D[LSA / neural embeddings]
 B --> F[Reciprocal rank fusion]
 D --> F
 F --> R[Optional cross-encoder]
 R --> O[Ranked results]
 F --> L[Pairwise LTR experiment]
 L --> O
```

## Quickstart

Python 3.12, no model or dataset downloads required for the synthetic demo.

```sh
python -m venv .venv
# Activate the virtual environment in your shell.
pip install -r requirements.txt
python -m unittest discover -s tests
python -m search_engine.evaluate
python -m search_engine.api
```

In another terminal:
```sh
curl 'http://127.0.0.1:8080/search?q=card%20fraud&mode=hybrid&k=5&category=security'
```

## Real benchmark: BEIR SciFact

Download the official [BEIR SciFact](https://huggingface.co/datasets/BeIR/scifact) split, derived from [SciFact](https://github.com/allenai/scifact). Raw dataset files are not committed. The loader verifies qrels and separates the 809 training queries from 300 held-out queries. Pairwise LTR uses only training judgments; index construction uses the fixed corpus.

```sh
python -m search_engine.download
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python -m search_engine.benchmark
```

| Method | NDCG@10 | Recall@10 | MRR@10 |
|---|---:|---:|---:|
| BM25 | .665 | .785 | .633 |
| LSA dense | .266 | .400 | .230 |
| RRF hybrid (LSA) | .442 | .642 | .387 |
| Pairwise LTR (LSA) | .659 | .786 | .624 |

The offline LSA baseline and its fusion are weaker than BM25 on this corpus. LTR improves fusion but does not beat BM25 in NDCG; no improvement claim is made. Exact results and SHA-256 dataset fingerprints: [results/scifact.json](results/scifact.json).

## Neural model experiments

Install CPU PyTorch first, then the tested optional dependency versions:

```sh
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
pip install -r requirements-neural.txt
python -m search_engine.evaluate --neural-model sentence-transformers/all-MiniLM-L6-v2@1110a243fdf4706b3f48f1d95db1a4f5529b4d41 --reranker-model cross-encoder/ms-marco-MiniLM-L-6-v2@233902d25c440f23af6f7d6e94d2946bac0bee0a --output results/demo-neural.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python -m search_engine.benchmark --neural sentence-transformers/all-MiniLM-L6-v2@1110a243fdf4706b3f48f1d95db1a4f5529b4d41 --output results/scifact-neural.json
python -m search_engine.rerank_benchmark
```

On the full 300-query SciFact test split, replacing LSA with pretrained MiniLM produced:

| Method | NDCG@10 | Recall@10 | MRR@10 |
|---|---:|---:|---:|
| BM25 | .665 | .785 | .633 |
| MiniLM dense | .645 | .783 | .605 |
| RRF hybrid (MiniLM) | .687 | .818 | .648 |
| **Pairwise LTR (MiniLM)** | **.711** | **.832** | **.676** |

The trained ranker improves NDCG by 0.046 absolute versus BM25 on this test split; no significance claim is made. See [results/scifact-neural.json](results/scifact-neural.json).

The cross-encoder demo was validated on 24 synthetic documents and 16 queries. On a fixed random subset of 50 SciFact test queries, reranking the top 20 BM25 candidates produced:

| Method | NDCG@10 | Recall@10 | MRR@10 |
|---|---:|---:|---:|
| BM25 (subset) | .642 | .757 | .624 |
| Cross-encoder | .705 | .793 | .698 |

The paired bootstrap 95% interval for the NDCG difference is [-0.001, 0.136], so a reliable improvement is not established. This subset is not comparable to the full test averages. See [results/rerank.json](results/rerank.json). The neural models are pretrained, not fine-tuned in this project.

## FAISS: exact vs approximate search

```sh
pip install -r requirements-ann.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python -m search_engine.ann
```

HNSW with efSearch=64 achieved **99.9% recall versus exact neighbors** on 5,183 LSA vectors and 300 queries; the saved index was reloaded for evaluation. This is vector-neighbor overlap, not relevance recall. Timings exclude embedding generation and are host-dependent. See [results/ann.json](results/ann.json).

## Docker and evaluation dashboard

```sh
docker build -t semantic-search .
docker run --rm -p 127.0.0.1:8080:8080 semantic-search
```

```sh
python -m search_engine.dashboard
python -m http.server --directory docs 8000
```

Open http://localhost:8000/dashboard.html for the aggregate results. CI runs unit and HTTP integration tests plus a separate Docker smoke check. The service is unauthenticated and intended for local demonstration only.

## Repository layout

| Path | Responsibility |
|---|---|
| search_engine/retrieval.py | BM25, LSA, FAISS exact, RRF, cross-encoder |
| search_engine/ltr.py | Pairwise ranking |
| search_engine/metadata.py | SQLite filter |
| search_engine/beir.py, benchmark.py | Dataset and evaluation |
| search_engine/ann.py, rerank_benchmark.py | Index and reranking experiments |
| search_engine/api.py | Local HTTP serving |
| docs/, results/, tests/ | Documentation, aggregate reports, tests |

Limitations: a single scientific-retrieval dataset, unjudged candidates treated as negatives for LTR, no online A/B test, and no production SLA or distributed infrastructure. See [architecture notes](docs/architecture.md), [contribution guide](CONTRIBUTING.md), [changelog](CHANGELOG.md) and [license](LICENSE). Third-party models and datasets retain their original terms.
