"""Build fine-tuning triples (query, gold passage, BM25 hard negatives) from the TRAIN split.
Held-out queries (see results/first_stage/holdout_queries.json) are excluded."""
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import argparse
import json
import random
from pathlib import Path
from data_utils import load_domain
from baselines import bm25_run


def build(data, dom, held, n_neg, lo, hi, seed):
    rng = random.Random(seed)
    ids, texts, qids, qtexts, qrels = load_domain(data, dom, "train", strip_html=True)
    run = bm25_run(ids, texts, qids, qtexts, k=hi, k1=1.5, b=0.75)
    text = dict(zip(ids, texts))
    qt = dict(zip(qids, qtexts))
    out = []
    for q in sorted(qrels):
        if q in held:
            continue
        gold = {d for d, r in qrels[q].items() if r > 0}
        pos = sorted(d for d in gold if d in text)
        if not pos:
            continue
        pool = [d for d, _ in run[q][lo:hi] if d not in gold]
        for p in pos:
            negs = rng.sample(pool, min(n_neg, len(pool)))
            out.append({"domain": dom, "qid": q, "query": qt[q], "pos": text[p],
                        "negs": [text[n] for n in negs]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--holdout", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-neg", type=int, default=4)
    ap.add_argument("--lo", type=int, default=10)
    ap.add_argument("--hi", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    holdout = json.load(open(a.holdout))
    doms = sorted(p.name for p in (Path(a.data) / "track1_tempo").iterdir() if p.is_dir())
    triples = []
    for d in doms:
        t = build(a.data, d, set(holdout.get(d, [])), a.n_neg, a.lo, a.hi, a.seed)
        triples += t
        print(d, len(t), "triples", flush=True)
    print("total triples:", len(triples), "| queries:", len({(x["domain"], x["qid"]) for x in triples}))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(triples, open(a.out, "w"))


if __name__ == "__main__":
    main()
