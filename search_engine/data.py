import json
from pathlib import Path
from search_engine.retrieval import Document

def load_corpus(path):
    documents=[]
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                item=json.loads(line)
                documents.append(Document(**item))
    return documents

def load_queries(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
