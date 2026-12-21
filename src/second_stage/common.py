"""Shared helpers for the second stage (reranker). Works for RETECO data v1.1 layout."""
import csv
import glob
import html
import json
import os
import re
from collections import defaultdict

T1_DOMAINS = ["bitcoin", "cardano", "economics", "genealogy", "history", "hsm",
              "iota", "law", "monero", "politics", "quant", "travel", "workplace"]
T2_DOMAINS = ["biology", "drones", "earth_science", "economics", "hardware", "law",
              "medicalsciences", "politics", "psychology", "robotics",
              "sustainable_living"]


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


_TAG = re.compile(r"<[^>]+>")


def clean(text):
    """Same cleaning as the first stage (strip_html=True): unescape HTML, collapse whitespace."""
    text = html.unescape(_TAG.sub(" ", text))
    return re.sub(r"\s+", " ", text).strip()


def load_qrels(path):
    qrels = defaultdict(dict)
    with open(path, encoding="utf-8") as f:
        for ln in f:
            p = ln.split()
            if len(p) >= 4:
                qrels[p[0]][p[2]] = int(p[3])
    return qrels


def clean_history(h, max_words):
    """Drop the 'No previous conversation.' placeholder; keep the MOST RECENT words."""
    if not h or h.strip().lower().startswith("no previous conversation"):
        return ""
    return " ".join(h.split()[-max_words:])


def get_query(topic, query_words=200, history_words=120):
    """THE ONE PLACE where the query string is built.
    Member 4 can later replace this function (same signature) with context-aware rewriting."""
    q = " ".join(topic["query"].split()[:query_words])
    if topic.get("history"):
        q = q + " [HISTORY] " + clean_history(topic["history"], history_words)
    return q.strip()


def load_topics(data_dir, subtrack, split, domains=None):
    """Return (topics, qrels). topics: qid -> {domain, query, history}."""
    topics, qrels = {}, {}
    if subtrack == "1a":
        track, all_domains = "track1_tempo", T1_DOMAINS
    elif subtrack == "2a":
        track, all_domains = "track2_recor", T2_DOMAINS
    else:
        raise ValueError("subtrack must be 1a or 2a")
    for dom in (domains or all_domains):
        base = os.path.join(data_dir, track, dom)
        if not os.path.isdir(base):
            print(f"[warn] missing domain folder {base}")
            continue
        if subtrack == "1a":
            for r in read_jsonl(os.path.join(base, f"examples_{split}.jsonl")):
                topics[r["id"]] = {"domain": dom, "query": clean(r["query"]), "history": ""}
        else:
            with open(os.path.join(base, f"benchmark_{split}.json"), encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                data = data.get("conversations", list(data.values()))
            for conv in data:
                for t in conv["turns"]:
                    qid = f"{conv['id']}_turn_{t['turn_id']}"
                    topics[qid] = {"domain": dom, "query": clean(t["query"]),
                                   "history": t.get("conversation_history", "")}
        for q, d in load_qrels(os.path.join(base, f"qrels_{split}.txt")).items():
            qrels[q] = d
    return topics, qrels


def load_docs(data_dir, subtrack, domain, needed):
    """Stream documents.jsonl and keep only the ids we need (saves RAM)."""
    track = "track1_tempo" if subtrack == "1a" else "track2_recor"
    docs = {}
    for r in read_jsonl(os.path.join(data_dir, track, domain, "documents.jsonl")):
        k = r.get("id", r.get("doc_id"))
        if k in needed:
            docs[k] = clean(str(r["content"])[:50000])
    return docs


def load_run(path, topk):
    """TREC run (one file, or a glob like runs/dev/fs_*.trec for per-domain files):
    qid Q0 docid rank score tag  ->  qid -> [(docid, score)] sorted, top-k."""
    run = defaultdict(list)
    files = sorted(glob.glob(path)) if any(c in path for c in "*?[") else [path]
    if not files:
        raise FileNotFoundError(path)
    for fp in files:
        with open(fp, encoding="utf-8") as f:
            for ln in f:
                p = ln.split()
                if len(p) >= 6:
                    run[p[0]].append((p[2], float(p[4])))
    return {q: sorted(v, key=lambda x: -x[1])[:topk] for q, v in run.items()}


def write_run(path, run, tag):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for q, items in run.items():
            for rank, (d, s) in enumerate(sorted(items, key=lambda x: -x[1]), 1):
                f.write(f"{q} Q0 {d} {rank} {s:.6f} {tag}\n")


def evaluate(run, qrels, topics):
    """Return dict with macro-over-domains nDCG@10 + per-domain values."""
    import pytrec_eval
    ev_q = {q: qrels[q] for q in run if q in qrels}
    ev = pytrec_eval.RelevanceEvaluator(ev_q, {"ndcg_cut.10"})
    res = ev.evaluate({q: dict(run[q]) for q in ev_q})
    by_dom = defaultdict(list)
    for q, m in res.items():
        by_dom[topics[q]["domain"]].append(m["ndcg_cut_10"])
    per_dom = {d: sum(v) / len(v) for d, v in by_dom.items()}
    macro = sum(per_dom.values()) / len(per_dom) if per_dom else 0.0
    return {"ndcg10_macro": macro, "per_domain": per_dom, "n_queries": len(ev_q)}


def recall_at_k(run, qrels, topics):
    """Macro-over-domains recall of the candidate list (the reranker's ceiling)."""
    by_dom = defaultdict(list)
    for q, items in run.items():
        if q not in qrels:
            continue
        gold = {d for d, r in qrels[q].items() if r > 0}
        if gold:
            got = {d for d, _ in items} & gold
            by_dom[topics[q]["domain"]].append(len(got) / len(gold))
    per_dom = [sum(v) / len(v) for v in by_dom.values()]
    return sum(per_dom) / len(per_dom) if per_dom else 0.0
