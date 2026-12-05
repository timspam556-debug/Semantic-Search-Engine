# Release review

| Finding | Fix |
|---|---|
| Two normalized query texts appear in both official splits | Added overlap audit, deterministic metric bounds and a clean-subset evaluation option |
| LTR and RRF used different candidate depths | Added matched RRF-50 baseline and paired query bootstrap |
| Best ranker only available in offline evaluation | Added optional train-on-startup LTR API mode |
| Repeated, unknown and blank HTTP parameters | Reject ambiguous parameters and bound request size |
| Duplicate corpus/query IDs or qrels could silently overwrite data | Reject duplicates, invalid grades and empty splits |
| Invalid metric cutoff or ranker request | Explicit validation, including LTR candidate capacity |
| Repeated ranker fitting accumulated old training IDs | Replace provenance after fitting |
| Filtered search could score the entire corpus for an empty category | Return empty result early |
| Documentation omitted candidate-depth and index timing distinctions | Clarified full scoring, ANN overlap and retrospective evaluation |

## Scope and limitations

The public SciFact split has 809 training and 300 test queries with disjoint IDs, but two exact normalized query text overlaps. The clean evaluation excludes those two test queries. The test split has been examined multiple times, so an independent external dataset is required for confirmatory generalization claims. Unjudged documents are treated as negatives in LTR. Neural models are pretrained and pinned; only the lightweight ranker is fitted. The local API is intentionally unauthenticated, and ANN timing is not end-to-end serving latency.
