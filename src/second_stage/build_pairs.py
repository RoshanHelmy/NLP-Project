"""Build (query, doc, label) training pairs for the cross-encoder.
Positives: qrels grade > 0. Hard negatives: stage-1 train candidates that are
not positives and not duplicates of a positive."""
import argparse, json, os, random
from common import T1_DOMAINS, get_query, load_docs, load_run, load_topics


def make_dup_finder(path):
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    n = 0
    if os.path.exists(path):
        m = json.load(open(path, encoding="utf-8"))
        if isinstance(m, dict):
            for k, v in m.items():
                for x in (v if isinstance(v, list) else [v]):
                    if isinstance(x, str):
                        union(str(k), x)
                        n += 1
        elif isinstance(m, list):
            for grp in m:
                if isinstance(grp, list) and grp:
                    for x in grp[1:]:
                        union(str(grp[0]), str(x))
                        n += 1
    return find, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cap-queries", type=int, default=150)
    ap.add_argument("--max-pos", type=int, default=8)
    ap.add_argument("--n-neg", type=int, default=6)
    ap.add_argument("--neg-skip", type=int, default=3)
    ap.add_argument("--neg-depth", type=int, default=50)
    ap.add_argument("--query-words", type=int, default=128)
    ap.add_argument("--doc-chars", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()

    rng = random.Random(a.seed)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    tot_p = tot_n = 0
    with open(a.out, "w", encoding="utf-8") as fo:
        for dom in T1_DOMAINS:
            rp = os.path.join(a.runs, f"fs_base_train_{dom}.trec")
            if not os.path.exists(rp):
                print(f"[skip] {dom}: no run file")
                continue
            topics, qrels = load_topics(a.data, "1a", "train", [dom])
            run = load_run(rp, a.neg_depth)
            dpath = os.path.join(a.data, "track1_tempo", dom, "duplicate_map.json")
            find, n_dup = make_dup_finder(dpath)

            qids = [q for q in topics
                    if any(r > 0 for r in qrels.get(q, {}).values())]
            rng.shuffle(qids)
            qids = qids[:a.cap_queries]

            plan, need, n_filtered = {}, set(), 0
            for q in qids:
                allpos = {d for d, r in qrels[q].items() if r > 0}
                pos = sorted(allpos)[:a.max_pos]
                pgroups = {find(d) for d in allpos}
                ranked = [d for d, _ in run.get(q, [])]
                pool = []
                for d in ranked[a.neg_skip:a.neg_depth]:
                    if d in allpos:
                        continue
                    if find(d) in pgroups:
                        n_filtered += 1
                        continue
                    pool.append(d)
                negs = rng.sample(pool, min(a.n_neg, len(pool)))
                plan[q] = (pos, negs)
                need.update(pos)
                need.update(negs)

            docs = load_docs(a.data, "1a", dom, need)
            np_, nn_ = 0, 0
            for q, (pos, negs) in plan.items():
                query = get_query(topics[q], a.query_words, 120)
                items = [(d, 1) for d in pos] + [(d, 0) for d in negs]
                for d, lab in items:
                    if d not in docs:
                        continue
                    row = {"domain": dom, "qid": q, "query": query,
                           "doc_id": d, "text": docs[d][:a.doc_chars],
                           "label": lab}
                    fo.write(json.dumps(row) + "\n")
                    np_ += lab
                    nn_ += 1 - lab
            tot_p += np_
            tot_n += nn_
            print(f"{dom:<11} queries={len(plan):>4} pos={np_:>5} neg={nn_:>5} "
                  f"dup_pairs_in_map={n_dup} negatives_dropped_as_dups={n_filtered}",
                  flush=True)
    print(f"TOTAL pos={tot_p} neg={tot_n} -> {a.out}")


if __name__ == "__main__":
    main()
