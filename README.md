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

**Clean retrospective result (298 queries):** NDCG@10 0.712, Recall@10 0.834 using MiniLM + pairwise LTR. The historical 300-query full-test result is retained below.

[Benchmark dashboard](docs/dashboard.html) · [Architecture](docs/architecture.md) · [API reference](docs/api.md) · [Release review](docs/review.md)

![Full-test benchmark preview](docs/assets/dashboard-preview.svg)

## Engineering highlights

- **Fuse ranks, not incompatible scores.** BM25 captures exact lexical matches and MiniLM retrieves semantic matches. Reciprocal rank fusion combines their rankings without requiring score calibration. On the clean retrospective SciFact split, RRF at pool 50 reached NDCG@10 0.692 versus 0.666 for BM25 and 0.646 for MiniLM alone. [Retrieval source](search_engine/retrieval.py#L28-L138).
- **Isolate the ranker's effect.** Pairwise logistic LTR learns from within-query relevance differences over the same 50 fused candidates used by the matched RRF baseline. NDCG@10 rose from 0.692 to 0.712; the paired query-bootstrap mean gain was +0.0203 (95% interval +0.0033 to +0.0372). The ranker cannot recover missing candidates, and unjudged candidates are weak negatives. [Ranker](search_engine/ltr.py#L13-L56) · [Benchmark](search_engine/benchmark.py#L43-L113).
- **Audit the split before reporting quality.** Two exact normalized test query texts also appeared in training despite disjoint IDs. The reproduced evaluation excludes those queries (298 of 300), retains input fingerprints and records per-query changes. Paraphrases and related claims can still overlap; this is exploratory, not a fresh independent test. [Clean evaluation and failure cases](docs/scifact-neural-clean.md) · [Split audit](search_engine/benchmark.py#L17-L40).

## Architecture

![Retrieval pipeline overview](docs/assets/architecture.svg)

```mermaid
flowchart TD
 Q[Query] --> M[SQLite category filter]
 M --> B[BM25 inverted index]
 M --> D[LSA / neural embeddings]
 B --> F[Reciprocal rank fusion]
 D --> F
 F --> R[Optional cross-encoder]
 R --> O[Ranked results]
 F --> L[Pairwise LTR]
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

Download the official [BEIR SciFact](https://huggingface.co/datasets/BeIR/scifact) split, derived from [SciFact](https://github.com/allenai/scifact). Raw dataset files are not committed. The loader verifies qrels and uses the official 809 training and 300 test query IDs. The review found two exact normalized query texts shared across these splits; see the overlap audit below. Pairwise LTR uses only training judgments; index construction uses the fixed corpus.

```sh
python -m search_engine.download
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python -m search_engine.benchmark
```

| Method | NDCG@10 | Recall@10 | MRR@10 |
|---|---:|---:|---:|
| BM25 | .665 | .785 | .633 |
| LSA dense | .266 | .400 | .230 |
| RRF hybrid (LSA), pool 100 | .442 | .642 | .387 |
| RRF hybrid (LSA), pool 50 | .456 | .667 | .399 |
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
| RRF hybrid (MiniLM), pool 100 | .687 | .818 | .648 |
| RRF hybrid (MiniLM), pool 50 | .691 | .830 | .651 |
| **Pairwise LTR (MiniLM)** | **.711** | **.832** | **.676** |

The trained ranker improves NDCG by 0.046 absolute versus BM25 on this test split. Against RRF with the same pool size of 50, the paired difference is +0.020, with a 95% query-bootstrap interval [0.003, 0.036]. This retrospective comparison does not establish generalization to new datasets. See [results/scifact-neural.json](results/scifact-neural.json).

The cross-encoder demo was validated on 24 synthetic documents and 16 queries. On a fixed random subset of 50 SciFact test queries, reranking the top 20 BM25 candidates produced:

| Method | NDCG@10 | Recall@10 | MRR@10 |
|---|---:|---:|---:|
| BM25 (subset) | .642 | .757 | .624 |
| Cross-encoder | .705 | .793 | .698 |

The paired bootstrap 95% interval for the NDCG difference is [-0.001, 0.136], so a reliable improvement is not established. This subset is not comparable to the full test averages. See [results/rerank.json](results/rerank.json). The neural models are pretrained, not fine-tuned in this project.

## Evaluation audit

The official train/test IDs do not overlap, but two test query texts exactly match training queries after case-folding and trimming. The full-test numbers above therefore remain exploratory. Use `--exclude-overlap` to evaluate only the 298 non-overlapping test queries without altering the original training set. The measured offline clean-subset results are in [results/scifact-clean.json](results/scifact-clean.json); BM25 NDCG@10 is 0.666 and LSA-LTR is 0.660. [The overlap report](results/overlap.json) gives rigorous worst-/best-case bounds on the non-overlapping means from the official aggregate metrics; these are not measured confidence intervals. For the neural LTR model, the previous aggregate implied a bound of [0.709, 0.716]. The new clean-subset run measured NDCG@10 **0.71245** (Recall 0.83445, MRR 0.67746), within that bound. The matched pool-50 RRF NDCG was 0.69219, a paired mean gain of 0.02025 (query-resampling 95% interval [0.00334, 0.03724]). See [clean neural report](docs/scifact-neural-clean.md) and [per-query observations](results/scifact-neural-clean.json). These are retrospective measurements on the already-inspected SciFact test split, not a new held-out dataset.

To regenerate separate clean neural results using pinned MiniLM, including per-query scores and rankings for a paired LTR versus pool-50 RRF analysis:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python -m search_engine.benchmark --neural sentence-transformers/all-MiniLM-L6-v2@1110a243fdf4706b3f48f1d95db1a4f5529b4d41 --exclude-overlap --include-per-query --output results/scifact-neural-clean.json
```

`paired_analysis` stores the fixed seed, 2,000 bootstrap resamples, paired mean NDCG difference (LTR minus RRF), query IDs, ranked document IDs and their judged grades. Raw corpus/query text and complete qrels are not included. The interval quantifies variation over test queries, not independent datasets or training seeds.


The audit also adds a matched RRF candidate depth of 50 and paired query bootstrap to the full-test reports. The official test set has already been examined several times; the audit is retrospective and not an untouched independent confirmation experiment. See [release review](docs/review.md).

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
