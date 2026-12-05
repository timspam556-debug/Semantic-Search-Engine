# Architecture and evaluation

- BM25 builds an in-memory inverted index. TF-IDF + truncated SVD is an offline semantic baseline.
- Dense neural search encodes documents with a pretrained transformer and uses FAISS IndexFlatIP. It retrieves the full score vector for exact filtered ranking; HNSW is a separate index benchmark, not the default serving path.
- Category filtering uses parameterized SQLite. For the demo, the database is in memory, rebuilt from the source corpus on startup.
- Hybrid retrieval merges rank lists via reciprocal rank fusion. The optional cross-encoder scores query-document pairs.
- Pairwise LTR trains logistic regression on within-query relevance differences, using BM25, dense similarity, RRF and token overlaps. Unjudged candidates are treated as negatives; this may introduce label noise.
- SciFact uses its official train/test query IDs. Documents form a fixed retrieval corpus shared by both splits. Test judgments are never used to fit the ranker. Two exact normalized query texts overlap across official splits despite distinct IDs; the clean evaluation excludes them and the official aggregate audit reports deterministic bounds.
- ANN recall@10 is overlap with an exact vector index, not relevance recall. ANN timing excludes embedding generation, HTTP and filtering.
- Latencies are host-specific sequential measurements, not production SLA guarantees.

## Audit clarification

Only positive lexical and dense scores are retained for candidate generation; zero/negative dense scores are not returned. The SQL filter restricts candidate selection, not the cost of computing the full dense score vector. The exact FAISS backend retrieves all document scores; ANN is a separate benchmark. RRF with 100 candidates per branch and LTR with 50 were originally reported together without a matched-pool baseline. The review adds RRF at 50 candidates per branch, identical to LTR's candidate generator, and a paired query bootstrap on test NDCG differences. This is retrospective exploratory evaluation, not an untouched confirmation set.
