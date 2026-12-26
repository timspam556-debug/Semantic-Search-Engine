# SciFact clean neural benchmark

A retrospective reproduction on the official BEIR SciFact corpus (5,183 documents), with the original 809 training query IDs and two known exact normalized duplicate test texts excluded (IDs `1292`, `870`; 298 test queries). Train/test IDs are disjoint. The four file fingerprints exactly match the historical neural report; no retraining on test judgments or new selection occurred. Near-duplicate or semantically related claims may remain.

## Reproduction

Base source `f72b779e5cabf8ab95a5d464cb40705fbaad38b2`; measured benchmark implementation Git blob `477c2e3dc179a56fea233050769030921b777d28`. Download SciFact using the existing `python -m search_engine.download`; archive SHA-256 `536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165`.

Python 3.12.16, NumPy 2.3.5, scikit-learn 1.8.0, torch 2.8.0+cpu, sentence-transformers 5.1.2, transformers 4.57.3, faiss-cpu 1.12.0; CPU-only shared virtual AMD EPYC 9V74 host. `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`. Model revision was downloaded in advance (Apache-2.0 metadata); benchmark invoked offline. One complete run; latency is descriptive, not an SLA.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m search_engine.benchmark --neural sentence-transformers/all-MiniLM-L6-v2@1110a243fdf4706b3f48f1d95db1a4f5529b4d41 --exclude-overlap --include-per-query --output results/scifact-neural-clean.json
```

The first invocation stopped before any measurement because FAISS was absent; the pinned dependency was installed and the complete invocation succeeded. Raw derived observations and exact fingerprints are in [JSON](../results/scifact-neural-clean.json) (SHA-256 `5498d7dd705dab386e12dd34ab36e82e18ead1c65575b8d7150b99d4beeab7d7`). Source dataset, model weights, query text and full qrels are not committed.

## Observed metrics

| Method | NDCG@10 | Recall@10 | MRR@10 | P95 ms |
|---|---:|---:|---:|---:|
| BM25 | 0.665765 | 0.786857 | 0.633672 | 85.90 |
| MiniLM dense | 0.646055 | 0.785235 | 0.605428 | 34.21 |
| Hybrid RRF pool100 | 0.687776 | 0.820022 | 0.649446 | 113.76 |
| Hybrid RRF pool50 | 0.692194 | 0.831767 | 0.651649 | 110.42 |
| Pairwise LTR pool50 | 0.712446 | 0.834452 | 0.677464 | 112.65 |

LTR and pool-50 RRF use the same BM25/dense input pool and RRF tie-breaking; LTR reorders the 50 fused candidates by supervised scores. Mean paired NDCG gain `+0.0202514`, 2,000 query-pair bootstrap draws (seed 42), percentile 95% interval `[0.00333688, 0.03724290]`. 41 improved, 34 worsened, 223 tied (tolerance `1e-12`). Query resampling does not capture uncertainty across training runs, datasets or related queries. The already-inspected split is exploratory.

## Error analysis

Select three largest gains and three largest losses by absolute direction-specific NDCG delta, tie broken lexicographically by query ID. The following judgments are from the fixed SciFact annotations. Grade zero denotes no positive judgment, not proven irrelevance. Observations identify ranking changes, not causal attributions to individual model features.

| Query ID | Judged positive doc | RRF → LTR rank | Δ NDCG | Observed explanation |
|---|---|---|---:|---|
| 1279 | 11335781 | 9 → 1 | +0.6990 | Immunotherapy adverse-effect claim: LTR moves the annotated autoimmune-side-effect paper ahead of competing unjudged papers. |
| 1278 | 11335781 | 6 → 1 | +0.6438 | Related claim with opposite polarity; the same relevant document is promoted. This pair illustrates possible dependence among queries even after exact-text filtering. |
| 644 | 13619127 | 6 → 1 | +0.6438 | Insulin and kidney-failure claim: LTR promotes the annotated diabetes-treatment outcome study. |
| 48 | 13734012 | 5 → outside top 10 | −0.3869 | UK prion-carrier estimate: the positive prevalence-survey result loses its top-10 slot to unjudged documents. |
| 715 | 18421962 | 5 → outside top 10 | −0.3869 | Ovarian microRNA claim: the annotated miRNA/target-abundance study is displaced. |
| 1137 | 33370 | 1 → 2 | −0.3691 | Glioblastoma A20 claim: unjudged document `470625` replaces the judged positive at rank one. |

These six examples describe rank and judgment changes. We do not infer that the system correctly reasons about claim polarity, clinical truth, or evidence outside the annotated corpus.
