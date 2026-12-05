# Local API

Start with `python -m search_engine.api`. The optional `--beir-root data/external/scifact` switches to SciFact.

| Method | Route | Description |
|---|---|---|
| GET | /health | Health check |
| GET | /search?q=... | Search documents |

Parameters: `q` (1–1000 characters), `k` (1–100), `mode` (bm25, dense, hybrid), optional `category`.

```sh
curl 'http://127.0.0.1:8080/search?q=phishing&mode=bm25&k=1'
```

The response includes a results array with id, title, category and score. Score scales differ by retrieval method; they are not probabilities. Invalid parameters return 400. Unknown routes return 404.

The server is a single-process demo, bound to localhost by default. It is not authenticated and has no production rate limits. Do not expose it publicly.

## Serve the trained ranking model

After downloading SciFact and installing optional neural dependencies:

```sh
python -m search_engine.api --beir-root data/external/scifact --neural-model sentence-transformers/all-MiniLM-L6-v2@1110a243fdf4706b3f48f1d95db1a4f5529b4d41 --train-ltr
```

Startup builds the corpus index and trains the ranker on train judgments only. This can take several minutes on CPU.

```sh
curl 'http://127.0.0.1:8080/search?q=vitamin%20D%20and%20bone%20health&mode=ltr&k=10'
```

LTR is available only with `--train-ltr` and supports k up to 50 (the candidate pool). Repeated, unknown, or blank numeric parameters are rejected; category filtering is applied to candidates before ranking.
