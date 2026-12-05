"""Render HTML from aggregate benchmark files, no raw corpus or remote assets."""
import json
from pathlib import Path
from html import escape

def generate():
    sections=[]
    for filename,title in [("scifact.json","SciFact · full test / offline baselines"),("scifact-neural.json","SciFact · full test / neural"),("rerank.json","SciFact · cross-encoder subset"),("ann.json","FAISS ANN index benchmark"),("demo-neural.json","Synthetic neural smoke test")]:
        path=Path("results")/filename
        if not path.exists():continue
        report=json.loads(path.read_text())
        rows=[]
        for method,values in report["methods"].items():
            cells="".join(f"<td>{escape(key)}: {v:.4f}</td>" for key,v in values.items())
            rows.append(f"<tr><th>{escape(method)}</th>{cells}</tr>")
        sections.append(f"<section><h2>{escape(title)}</h2><table>{''.join(rows)}</table></section>")
    html="<!doctype html><html lang='en'><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>Semantic Search benchmark</title><style>body{background:#101827;color:#e5edf8;font:16px system-ui;max-width:1100px;margin:auto;padding:30px}h1{font-size:40px}h2{color:#72e3cd}section{background:#1b283c;padding:20px;border:1px solid #34455a;border-radius:12px;margin:20px 0;overflow:auto}table{width:100%;border-collapse:collapse}td,th{padding:12px;text-align:left;border-bottom:1px solid #34455a}p{color:#aabbd0}</style><h1>Semantic Search Engine</h1><p>5,183 documents · 809 training queries · 300 test queries · aggregate reports</p>"+"".join(sections)+"<p>ANN recall is overlap with exact neighbors, not relevance recall. Latency is local sequential measurement. The reranker subset is not directly comparable to full test averages.</p></html>"
    Path("docs/dashboard.html").write_text(html,encoding="utf-8")

if __name__=="__main__":generate()
