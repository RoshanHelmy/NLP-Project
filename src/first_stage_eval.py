"""Evaluate BM25 / dense / hybrid first-stage retrieval; optionally write TREC run files.
Metrics: nDCG@10 (official), recall@10/100/1000, macro-averaged over domains."""
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import argparse
import json
from pathlib import Path
import numpy as np
from data_utils import load_domain
from baselines import ndcg10, write_trec
import first_stage_retrieve as R


def metrics(run, qrels):
    rec = {10: [], 100: [], 1000: []}
    for q, rel in qrels.items():
        pos = {d for d, r in rel.items() if r > 0}
        if not pos or q not in run:
            continue
        ranked = [d for d, _ in run[q]]
        for k in rec:
            rec[k].append(len(pos & set(ranked[:k])) / len(pos))
    out = {"ndcg10": round(ndcg10({q: run[q] for q in qrels if q in run}, qrels), 4)}
    out.update({f"R@{k}": round(float(np.mean(v)), 4) for k, v in rec.items()})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default=R.BASE_MODEL, help="HF name or local folder of a fine-tuned encoder")
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--split", default="dev", choices=["train", "dev"])
    ap.add_argument("--domains", nargs="*", default=None, help="default: all 13")
    ap.add_argument("--holdout", default=None, help="holdout_queries.json: evaluate only those train queries")
    ap.add_argument("--methods", nargs="+", default=["bm25", "dense", "hybrid"])
    ap.add_argument("--w-dense", type=float, default=2.0)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--log", default="results/first_stage/script_runs.jsonl")
    ap.add_argument("--trec-dir", default=None, help="write the hybrid run per domain here")
    ap.add_argument("--queries", default=None, help="json qid->text overriding the query text")
    ap.add_argument("--qtag", default="", help="suffix for the BM25 cache name when --queries is used")
    ap.add_argument("--per-query-out", default=None, help="write per-query nDCG@10 json")
    a = ap.parse_args()

    doms = a.domains or sorted(p.name for p in (Path(a.data) / "track1_tempo").iterdir() if p.is_dir())
    holdout = json.load(open(a.holdout)) if a.holdout else None
    need_dense = any(m in ("dense", "hybrid") for m in a.methods)
    model = R.load_encoder(a.model) if need_dense else None
    enc_tag = Path(a.model).name
    rows = {m: {} for m in a.methods}
    pq = {}
    qmap = json.load(open(a.queries)) if a.queries else None

    for dom in doms:
        ids, texts, qids, qtexts, qrels = load_domain(a.data, dom, a.split, strip_html=True)
        if qmap is not None:
            qtexts = [qmap.get(q, t) for q, t in zip(qids, qtexts)]
        if holdout is not None:
            keep = set(holdout.get(dom, []))
            qrels = {q: r for q, r in qrels.items() if q in keep}
            if not qrels:
                continue
        runs = {}
        if "bm25" in a.methods or "hybrid" in a.methods:
            runs["bm25"] = R.bm25_cached(ids, texts, qids, qtexts, a.cache_dir, f"{a.split}_{dom}{a.qtag}")
        if need_dense:
            runs["dense"] = R.dense_run(model, ids, texts, qids, qtexts, a.cache_dir, enc_tag)
        if "hybrid" in a.methods:
            runs["hybrid"] = R.rrf([runs["bm25"], runs["dense"]], [1.0, a.w_dense], depth=1000)
        for m in a.methods:
            rows[m][dom] = metrics(runs[m], qrels)
            for q in qrels:
                if q in runs[m]:
                    pq.setdefault(m, {})[q] = ndcg10({q: runs[m][q]}, {q: qrels[q]})
            print(f"{m:7s} {dom:10s} {rows[m][dom]}  (n_q={len(qrels)})", flush=True)
        if a.trec_dir and "hybrid" in runs:
            os.makedirs(a.trec_dir, exist_ok=True)
            write_trec(runs["hybrid"], f"{a.trec_dir}/{a.tag}_{a.split}_{dom}.trec", a.tag)
        del runs

    if a.per_query_out:
        os.makedirs(os.path.dirname(a.per_query_out) or ".", exist_ok=True)
        json.dump(pq, open(a.per_query_out, "w"))
    summary = {}
    for m in a.methods:
        macro = {k: round(float(np.mean([r[k] for r in rows[m].values()])), 4)
                 for k in ["ndcg10", "R@10", "R@100", "R@1000"]}
        summary[m] = {"per_domain": rows[m], "macro": macro}
        print(f"MACRO {m:7s} {macro}", flush=True)
    os.makedirs(os.path.dirname(a.log) or ".", exist_ok=True)
    with open(a.log, "a") as f:
        f.write(json.dumps({"tag": a.tag, "model": a.model, "split": a.split, "holdout": bool(a.holdout),
                            "w_dense": a.w_dense, "domains": doms, "results": summary}) + "\n")


if __name__ == "__main__":
    main()
