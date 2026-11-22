"""First-stage evaluation harness (member 2).
Runs any retrieval variant through identical metrics and logs every experiment.
Module:  import eval_harness as H; H.eval_domains(run_fn, tag="...")
Script:  RETECO_DATA=/path/to/reteco_data python src/eval_harness.py   (BM25 reference row)
"""
import json, os, random, time
import numpy as np
import pytrec_eval
from data_utils import load_domain
from baselines import ndcg10

DATA_ROOT = os.environ.get("RETECO_DATA", "reteco_data")
LOG = os.environ.get("RETECO_LOG", "results/first_stage/experiments.jsonl")
DEV_DOMAINS = ["law", "quant", "cardano", "workplace"]
_DATA = {}


def get(dom, split="train"):
    if (dom, split) not in _DATA:
        _DATA[(dom, split)] = load_domain(DATA_ROOT, dom, split, strip_html=True)
    return _DATA[(dom, split)]  # ids, texts, qids, qtexts, qrels


def set_seed(s=42):
    random.seed(s); np.random.seed(s)
    try:
        import torch
        torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    except ImportError:
        pass


def recall_at(run, qrels, ks=(10, 100, 1000)):
    out = {k: [] for k in ks}
    for q, rel in qrels.items():
        pos = {d for d, r in rel.items() if r > 0}
        if not pos or q not in run:
            continue
        ranked = [d for d, _ in run[q]]
        for k in ks:
            out[k].append(len(pos & set(ranked[:k])) / len(pos))
    return {k: round(float(np.mean(v)), 4) for k, v in out.items()}


def metrics(run, qrels):
    r = recall_at(run, qrels)
    return {"ndcg10": round(ndcg10(run, qrels), 4), "R@10": r[10], "R@100": r[100], "R@1000": r[1000]}


def eval_domains(run_fn, tag, domains=DEV_DOMAINS, split="train", seed=42):
    """run_fn(ids, texts, qids, qtexts) -> {qid: [(docid, score), ...]} with the top 1000 per query."""
    set_seed(seed)
    rows, runs = {}, {}
    for dom in domains:
        ids, texts, qids, qtexts, qrels = get(dom, split)
        t0 = time.time()
        runs[dom] = run_fn(ids, texts, qids, qtexts)
        rows[dom] = metrics(runs[dom], qrels)
        rows[dom]["sec"] = round(time.time() - t0, 1)
        print(dom, rows[dom], flush=True)
    macro = {k: round(float(np.mean([r[k] for r in rows.values()])), 4)
             for k in ["ndcg10", "R@10", "R@100", "R@1000"]}
    print("MACRO", macro)
    os.makedirs(os.path.dirname(LOG) or ".", exist_ok=True)
    with open(LOG, "a") as f:
        f.write(json.dumps({"tag": tag, "split": split, "seed": seed, "domains": domains,
                            "per_domain": rows, "macro": macro}) + "\n")
    return runs, macro


def per_query_ndcg(run, qrels):
    rd = {q: {d: s for d, s in l} for q, l in run.items()}
    res = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut.10"}).evaluate(rd)
    return {q: v["ndcg_cut_10"] for q, v in res.items()}


def compare_runs(dom, run_a, run_b, split="train", top=5):
    ids, texts, qids, qtexts, qrels = get(dom, split)
    a, b = per_query_ndcg(run_a, qrels), per_query_ndcg(run_b, qrels)
    d = {q: b[q] - a[q] for q in a if q in b}
    better = sum(v > 1e-9 for v in d.values()); worse = sum(v < -1e-9 for v in d.values())
    print(f"{dom}: better={better} worse={worse} same={len(d) - better - worse}")
    qt = dict(zip(qids, qtexts))
    for q, v in sorted(d.items(), key=lambda kv: kv[1])[:top] + sorted(d.items(), key=lambda kv: -kv[1])[:top]:
        print(f"  {v:+.3f}  {q}: {qt[q][:100]}")


if __name__ == "__main__":
    import argparse
    from baselines import bm25_run
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--domains", nargs="*", default=DEV_DOMAINS)
    a = ap.parse_args()
    fn = lambda ids, texts, qids, qtexts: bm25_run(ids, texts, qids, qtexts, k=1000, k1=1.5, b=0.75)
    eval_domains(fn, tag="bm25_baseline", domains=a.domains, split=a.split)
