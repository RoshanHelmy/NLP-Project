"""Build query variants (qid -> text) for first-stage experiments.
Reads only examples_<split>.jsonl and the NON-gold fields of guidance_<split>.jsonl.
Never touches gold_ids, gold_answers, retrieval_plan or gold_passage_annotations."""
import argparse, json, os
from pathlib import Path
from data_utils import clean

G_SUM = ("query_summary",)
G_TIME = ("key_time_anchors", "query_temporal_signals")
G_ALL = ("query_summary", "key_time_anchors", "query_temporal_signals", "query_temporal_events")


def rd(p):
    with open(p, encoding="utf-8") as f:
        for l in f:
            if l.strip():
                yield json.loads(l)


def gtext(g, fields):
    parts = []
    for k in fields:
        v = (g or {}).get(k)
        if isinstance(v, list):
            parts += [str(x) for x in v]
        elif v:
            parts.append(str(v))
    return " ".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--out", default="results/query_handling")
    ap.add_argument("--body-words", type=int, default=120)
    a = ap.parse_args()
    t1 = Path(a.data) / "track1_tempo"
    V = {k: {} for k in ["orig", "title2", "trunc", "g_sum", "g_time", "g_all"]}
    n_noguide = 0
    for dom in sorted(p.name for p in t1.iterdir() if p.is_dir()):
        gp = t1 / dom / f"guidance_{a.split}.jsonl"
        guide = {r["id"]: r.get("query_guidance") for r in rd(gp)} if gp.exists() else {}
        for r in rd(t1 / dom / f"examples_{a.split}.jsonl"):
            q = r["id"]
            title, _, body = r["query"].partition("\n")
            title, body = clean(title, strip_html=True), clean(body, strip_html=True)
            orig = clean(r["query"], strip_html=True)
            g = guide.get(q)
            n_noguide += g is None
            V["orig"][q] = orig
            V["title2"][q] = f"{title} {orig}"
            V["trunc"][q] = f"{title} {' '.join(body.split()[:a.body_words])}".strip()
            V["g_sum"][q] = f"{orig} {gtext(g, G_SUM)}".strip()
            V["g_time"][q] = f"{orig} {gtext(g, G_TIME)}".strip()
            V["g_all"][q] = f"{orig} {gtext(g, G_ALL)}".strip()
    os.makedirs(a.out, exist_ok=True)
    for k, v in V.items():
        json.dump(v, open(f"{a.out}/queries_{a.split}_{k}.json", "w"))
    print({k: len(v) for k, v in V.items()}, "| queries without guidance:", n_noguide // len(V))


if __name__ == "__main__":
    main()
