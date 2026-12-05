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
