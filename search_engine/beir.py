"""Load BEIR's fixed SciFact train/test splits; raw corpus remains untracked."""
import csv
import hashlib
import json
from pathlib import Path
from search_engine.retrieval import Document

def load(root, split):
    root=Path(root)
    if split not in {"train","test"}:
        raise ValueError("invalid split")
    def rows(path):
        with path.open(encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    docs=[Document(str(r["_id"]),r.get("title",""),r["text"],"science") for r in rows(root/"corpus.jsonl")]
    query_rows=rows(root/"queries.jsonl")
    queries={str(r["_id"]):r["text"] for r in query_rows}
    if len(queries)!=len(query_rows) or len({d.id for d in docs})!=len(docs):
        raise ValueError("duplicate document or query ID")
    qrels={}
    with (root/"qrels"/f"{split}.tsv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f,delimiter="\t"):
            rel=qrels.setdefault(r["query-id"],{})
            if r["corpus-id"] in rel:raise ValueError("duplicate relevance judgment")
            rel[r["corpus-id"]]=int(r["score"])
    ids={d.id for d in docs}
    if not qrels or any(q not in queries or not set(rel)<=ids or any(v<0 for v in rel.values()) or not any(v>0 for v in rel.values()) for q,rel in qrels.items()):
        raise ValueError("invalid qrels")
    return docs,[{"id":q,"query":queries[q],"relevance":rel} for q,rel in sorted(qrels.items())]

def fingerprint(root):
    root=Path(root)
    return {p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob("*")) if p.is_file()}
