"""Fuse a first-stage run with a reranker run by z-score interpolation.
alpha=0 -> stage 1 only, alpha=1 -> reranker only."""
import argparse, json, os
import numpy as np
from common import evaluate, load_run, load_topics, write_run


def zscores(run):
    out = {}
    for q, items in run.items():
        s = np.array([sc for _, sc in items], dtype=float)
        mu, sd = s.mean(), (s.std() or 1.0)
        out[q] = {d: (sc - mu) / sd for d, sc in items}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--subtrack", choices=["1a", "2a"], default="1a")
    ap.add_argument("--split", choices=["train", "dev"], default="dev")
    ap.add_argument("--stage1", required=True)
    ap.add_argument("--rerank", required=True)
    ap.add_argument("--topk", type=int, default=100)
    ap.add_argument("--alpha", type=float, default=None)
    ap.add_argument("--out", default="results/second_stage")
    ap.add_argument("--tag", default="fused")
    a = ap.parse_args()

    topics, qrels = load_topics(a.data, a.subtrack, a.split)
    z1 = zscores(load_run(a.stage1, a.topk))
    z2 = zscores(load_run(a.rerank, a.topk))
    qids = [q for q in z2 if q in z1]

    def fuse(alpha):
        run = {}
        for q in qids:
            run[q] = [(d, alpha * z2[q][d] + (1 - alpha) * z1[q].get(d, -3.0))
                      for d in z2[q]]
        return run

    sweep = {}
    for i in range(11):
        al = i / 10
        sweep[al] = evaluate(fuse(al), qrels, topics)["ndcg10_macro"]
        print(f"alpha={al:.1f}  macro nDCG@10 = {sweep[al]:.4f}")
    best = max(sweep, key=sweep.get)
    print(f"best alpha = {best}  ->  {sweep[best]:.4f}")

    os.makedirs(a.out, exist_ok=True)
    name = f"{a.subtrack}_{a.split}_{a.tag}"
    summary = {"args": vars(a), "sweep": sweep, "best_alpha": best}
    with open(os.path.join(a.out, f"fusion_{name}.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    if a.alpha is not None:
        write_run(os.path.join(a.out, f"run_{name}.trec"), fuse(a.alpha), a.tag)


if __name__ == "__main__":
    main()
