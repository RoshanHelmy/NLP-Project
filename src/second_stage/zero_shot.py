"""Zero-shot cross-encoder reranking of a first-stage TREC run (RETECO 1a / 2a).

Example (smoke test, 1 small domain):
  python src/second_stage/zero_shot.py --data reteco_data --subtrack 1a --split dev \
      --run results/first_stage/YOUR_RUN.trec --domains iota --topk 50
"""
import argparse
import json
import os
import time
from collections import defaultdict

from tqdm import tqdm

from common import (evaluate, get_query, load_docs, load_run, load_topics,
                    recall_at_k, write_run)


def chunk_text(text, size, stride, max_chunks):
    w = text.split()
    if len(w) <= size:
        return [text]
    chunks, i = [], 0
    while i < len(w) and len(chunks) < max_chunks:
        chunks.append(" ".join(w[i:i + size]))
        if i + size >= len(w):
            break
        i += stride
    return chunks


def score_docs(model, query, docs, args):
    """docs: list of (doc_id, text). Returns list of (doc_id, score)."""
    pairs, owner = [], []
    for j, (_, text) in enumerate(docs):
        chunks = [text[:4000]] if args.mode == "first" else chunk_text(
            text, args.chunk_words, args.chunk_stride, args.max_chunks)
        for c in chunks:
            pairs.append((query, c))
            owner.append(j)
    scores = model.predict(pairs, batch_size=args.batch_size, show_progress_bar=False)
    best = [-1e9] * len(docs)
    for o, s in zip(owner, scores):
        best[o] = max(best[o], float(s))
    return [(docs[j][0], best[j]) for j in range(len(docs))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="reteco_data folder")
    ap.add_argument("--subtrack", choices=["1a", "2a"], required=True)
    ap.add_argument("--split", choices=["train", "dev"], default="dev")
    ap.add_argument("--run", required=True, help="first-stage TREC run file, or a glob for per-domain files")
    ap.add_argument("--model", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    ap.add_argument("--topk", type=int, default=100)
    ap.add_argument("--mode", choices=["first", "max"], default="max",
                    help="first=truncate doc, max=best chunk")
    ap.add_argument("--chunk-words", type=int, default=200)
    ap.add_argument("--chunk-stride", type=int, default=100)
    ap.add_argument("--max-chunks", type=int, default=4)
    ap.add_argument("--query-words", type=int, default=200)
    ap.add_argument("--history-words", type=int, default=120)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--domains", nargs="*", default=None)
    ap.add_argument("--max-queries", type=int, default=None, help="per domain (smoke test)")
    ap.add_argument("--out", default="results/second_stage")
    ap.add_argument("--tag", default="zs")
    ap.add_argument("--queries", default=None, help="json qid->text overriding get_query")
    args = ap.parse_args()
    qmap = json.load(open(args.queries)) if args.queries else None

    from sentence_transformers import CrossEncoder
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}  model={args.model}")
    model = CrossEncoder(args.model, max_length=512, device=device)

    topics, qrels = load_topics(args.data, args.subtrack, args.split, args.domains)
    stage1 = load_run(args.run, args.topk)
    stage1 = {q: v for q, v in stage1.items() if q in topics}
    if not stage1:
        raise SystemExit("No query ids from the run file match the topics. "
                         "Check --subtrack/--split and the run file's id format.")

    by_dom = defaultdict(list)
    for q in stage1:
        by_dom[topics[q]["domain"]].append(q)

    reranked, missing, t0 = {}, 0, time.time()
    for dom, qids in by_dom.items():
        if args.max_queries:
            qids = qids[:args.max_queries]
        needed = {d for q in qids for d, _ in stage1[q]}
        docs = load_docs(args.data, args.subtrack, dom, needed)
        for q in tqdm(qids, desc=dom):
            cands = [(d, docs[d]) for d, _ in stage1[q] if d in docs]
            missing += len(stage1[q]) - len(cands)
            qtext = (" ".join(qmap[q].split()[:args.query_words]) if qmap and q in qmap
                     else get_query(topics[q], args.query_words, args.history_words))
            reranked[q] = score_docs(model, qtext, cands, args)
    if missing:
        print(f"[warn] {missing} candidate ids were not found in the corpus "
              f"(wrong data version? v1.1 expected for Track 1)")

    used = {q: stage1[q] for q in reranked}
    m1, m2 = evaluate(used, qrels, topics), evaluate(reranked, qrels, topics)
    print(f"\nqueries evaluated      : {m2['n_queries']}")
    print(f"candidate Recall@{args.topk:<4}   : {recall_at_k(used, qrels, topics):.4f}  (ceiling)")
    print(f"stage-1 nDCG@10 (macro): {m1['ndcg10_macro']:.4f}")
    print(f"reranked nDCG@10       : {m2['ndcg10_macro']:.4f}")
    print(f"{'domain':<22}{'stage1':>8}{'rerank':>8}")
    for d in sorted(m2["per_domain"]):
        print(f"{d:<22}{m1['per_domain'].get(d, 0):>8.4f}{m2['per_domain'][d]:>8.4f}")
    print(f"time: {time.time() - t0:.0f}s")

    name = f"{args.subtrack}_{args.split}_{args.tag}"
    write_run(os.path.join(args.out, f"run_{name}.trec"), reranked, args.tag)
    with open(os.path.join(args.out, f"metrics_{name}.json"), "w") as f:
        json.dump({"args": vars(args), "stage1": m1, "reranked": m2}, f, indent=2)


if __name__ == "__main__":
    main()
