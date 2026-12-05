# Architecture and evaluation

- BM25 builds an in-memory inverted index. TF-IDF + truncated SVD is an offline semantic baseline.
- Dense neural search encodes documents with a pretrained transformer and uses FAISS IndexFlatIP. It retrieves the full score vector for exact filtered ranking; HNSW is a separate index benchmark, not the default serving path.
- Category filtering uses parameterized SQLite. For the demo, the database is in memory, rebuilt from the source corpus on startup.
- Hybrid retrieval merges rank lists via reciprocal rank fusion. The optional cross-encoder scores query-document pairs.
- Pairwise LTR trains logistic regression on within-query relevance differences, using BM25, dense similarity, RRF and token overlaps. Unjudged candidates are treated as negatives; this may introduce label noise.
- SciFact uses its official train/test query IDs. Documents form a fixed retrieval corpus shared by both splits. Test judgments are never used to fit the ranker.
- ANN recall@10 is overlap with an exact vector index, not relevance recall. ANN timing excludes embedding generation, HTTP and filtering.
- Latencies are host-specific sequential measurements, not production SLA guarantees.
