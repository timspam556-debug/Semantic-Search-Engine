"""Render an offline benchmark dashboard and GitHub preview from aggregate reports."""
import json
from pathlib import Path
from html import escape

def load(name):
    return json.loads((Path("results")/name).read_text())

def preview(report):
    rows=report["methods"]
    methods=[("bm25","BM25"),("dense","MiniLM dense"),("hybrid","RRF hybrid"),("hybrid_pool50","RRF / pool 50"),("pairwise_ltr","Pairwise LTR")]
    parts=['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="460" viewBox="0 0 1200 460">','<rect width="1200" height="460" rx="16" fill="#101827"/>','<g font-family="Arial,sans-serif">']
    def text(x,y,label,size=18,color="#e5edf8",weight="normal"):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}">{escape(str(label))}</text>')
    text(36,37,"BEIR SCIFACT / FULL HELD-OUT TEST",16,"#72e3cd","bold")
    text(36,85,"Neural retrieval benchmark",36,weight="bold")
    text(36,119,f'{report["corpus_size"]:,} documents · {report["test_queries"]} queries · NDCG@10',18,"#aabbd0")
    for i,(key,label) in enumerate((m for m in methods if m[0] in rows)):
        y=158+i*51; v=rows[key]["ndcg"]
        text(36,y+24,label,20)
        parts.append(f'<rect x="292" y="{y}" width="710" height="30" rx="6" fill="#29394d"/><rect x="292" y="{y}" width="{710*v:.2f}" height="30" rx="6" fill="{ "#38bca7" if key=="pairwise_ltr" else "#647d9c"}"/>')
        text(1020,y+23,f"{v:.3f}",22,weight="bold")
    text(36,439,"Exploratory evaluation · no production SLA · scores from committed reports",16,"#aabbd0")
    parts.append("</g></svg>")
    Path("docs/assets/dashboard-preview.svg").write_text("\n".join(parts)+"\n")

def generate():
    sections=[]
    for filename,title in [("scifact.json","SciFact · full test / offline baselines"),("scifact-neural.json","SciFact · full test / neural"),("scifact-clean.json","SciFact · non-overlapping test / offline"),("scifact-neural-clean.json","SciFact · non-overlapping test / neural"),("rerank.json","SciFact · cross-encoder subset"),("ann.json","FAISS ANN index benchmark"),("demo-neural.json","Synthetic neural smoke test")]:
        path=Path("results")/filename
        if not path.exists():continue
        report=load(filename); labels=list(next(iter(report["methods"].values())))
        rows=[]
        for method,values in report["methods"].items():
            cells="".join(f"<td>{values[key]:.4f}</td>" for key in labels)
            rows.append(f"<tr><th>{escape(method)}</th>{cells}</tr>")
        headings="".join(f"<th>{escape(key)}</th>" for key in labels)
        ci=report.get("paired_ltr_vs_matched_rrf_ndcg_95ci",report.get("paired_ndcg_delta_95ci"))
        note=f"<p>Paired NDCG difference, 95% bootstrap interval: [{ci[0]:.4f}, {ci[1]:.4f}]</p>" if ci else ""
        sections.append(f"<section><h2>{escape(title)}</h2><table><tr><th>Method</th>{headings}</tr>{''.join(rows)}</table>{note}</section>")
    report=load("scifact-neural.json"); best=report["methods"]["pairwise_ltr"]
    html="<!doctype html><html lang='en'><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>Semantic Search benchmark</title><style>body{background:#101827;color:#e5edf8;font:16px system-ui;max-width:1100px;margin:auto;padding:30px}h1{font-size:40px}h2{color:#72e3cd}section{background:#1b283c;padding:20px;border:1px solid #34455a;border-radius:12px;margin:20px 0;overflow:auto}table{width:100%;border-collapse:collapse}td,th{padding:12px;text-align:left;border-bottom:1px solid #34455a}p{color:#aabbd0}.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:14px}.cards section{margin:0}.kpi{font-size:34px;font-weight:bold;color:#72e3cd}</style><h1>Semantic Search Engine</h1><p>5,183 documents · 809 training queries · 300 test queries · aggregate reports</p>"
    html+=f"<div class='cards'><section>NDCG@10<div class='kpi'>{best['ndcg']:.3f}</div></section><section>Recall@10<div class='kpi'>{best['recall']:.1%}</div></section><section>MRR@10<div class='kpi'>{best['mrr']:.3f}</div></section></div>"
    html+="".join(sections)+"<p>ANN recall is overlap with exact neighbors, not relevance recall. Latency is local sequential measurement. The reranker subset is not directly comparable to full test averages.</p></html>"
    Path("docs/dashboard.html").write_text(html,encoding="utf-8")
    preview(report)

if __name__=="__main__":generate()
