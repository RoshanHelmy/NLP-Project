"""RETECO 1a own baselines: TF-IDF and tunable BM25."""
import argparse, itertools
from pathlib import Path
import numpy as np

from data_utils import load_domain

def bm25_run(doc_ids, doc_texts, q_ids, q_texts, k=100, k1=1.5, b=0.75, stop=True, stem=True):
    import bm25s
    stemmer = None
    if stem:
        import Stemmer
        stemmer = Stemmer.Stemmer("english")
    sw = "en" if stop else None
    corpus_tok = bm25s.tokenize(doc_texts, stopwords=sw, stemmer=stemmer, show_progress=False)
    retr = bm25s.BM25(k1=k1, b=b)
    retr.index(corpus_tok, show_progress=False)
    q_tok = bm25s.tokenize(q_texts, stopwords=sw, stemmer=stemmer, show_progress=False)
    res, sc = retr.retrieve(q_tok, k=min(k, len(doc_ids)), show_progress=False)
    return {q: [(doc_ids[j], float(s)) for j, s in zip(res[i], sc[i])] for i, q in enumerate(q_ids)}


def tfidf_run(doc_ids, doc_texts, q_ids, q_texts, k=100):
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(lowercase=True, stop_words="english", sublinear_tf=True)
    X = vec.fit_transform(doc_texts)
    Q = vec.transform(q_texts)
    run = {}
    for s in range(0, Q.shape[0], 32):
        S = (Q[s:s + 32] @ X.T).toarray()
        for r in range(S.shape[0]):
            top = np.argsort(-S[r])[:k]
            run[q_ids[s + r]] = [(doc_ids[j], float(S[r][j])) for j in top]
    return run


def ndcg10(run, qrels):
    import pytrec_eval
    run_d = {q: {d: s for d, s in lst} for q, lst in run.items()}
    res = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut.10"}).evaluate(run_d)
    return float(np.mean([v["ndcg_cut_10"] for v in res.values()]))


def write_trec(run, path, tag):
    with open(path, "w", encoding="utf-8") as f:
        for q, lst in run.items():
            for rank, (d, s) in enumerate(lst, 1):
                f.write(f"{q}\tQ0\t{d}\t{rank}\t{s:.6f}\t{tag}\n")

def evaluate_config(args, domains, method, k1, b, stop, stem, save=False):
    scores = []
    for dom in domains:
        ids, texts, qids, qtexts, qrels = load_domain(
            args.data, dom, args.split, args.strip_urls, args.strip_html, args.title_only)
        if method == "tfidf":
            run = tfidf_run(ids, texts, qids, qtexts)
        else:
            run = bm25_run(ids, texts, qids, qtexts, k1=k1, b=b, stop=stop, stem=stem)
        s = ndcg10(run, qrels)
        scores.append(s)
        if save:
            out = Path(args.out)
            out.mkdir(parents=True, exist_ok=True)
            write_trec(run, out / f"{method}_{args.split}_{dom}.trec", method)
            print(f"  {dom}: {s:.4f}")
    return float(np.mean(scores))


def grid_search(args, domains):
    
    import bm25s
    stemmer = None
    if not args.no_stem:
        import Stemmer
        stemmer = Stemmer.Stemmer("english")
    sw = None if args.no_stop else "en"
    results = {}
    for dom in domains:
        ids, texts, qids, qtexts, qrels = load_domain(
            args.data, dom, args.split, args.strip_urls, args.strip_html, args.title_only)
        corpus_tok = bm25s.tokenize(texts, stopwords=sw, stemmer=stemmer, show_progress=False)
        q_tok = bm25s.tokenize(qtexts, stopwords=sw, stemmer=stemmer, show_progress=False)
        for k1 in args.k1s:
            for b in args.bs:
                retr = bm25s.BM25(k1=k1, b=b)
                retr.index(corpus_tok, show_progress=False)
                res, sc = retr.retrieve(q_tok, k=min(100, len(ids)), show_progress=False)
                run = {q: [(ids[j], float(s)) for j, s in zip(res[i], sc[i])] for i, q in enumerate(qids)}
                results.setdefault((k1, b), []).append(ndcg10(run, qrels))
        print(f"finished {dom}", flush=True)
    print("\nMacro nDCG@10 over", domains)
    for (k1, b), v in sorted(results.items(), key=lambda kv: -np.mean(kv[1])):
        print(f"  k1={k1}  b={b}  ->  {np.mean(v):.4f}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="reteco_data")
    ap.add_argument("--split", default="train", choices=["train", "dev"])
    ap.add_argument("--domains", nargs="*", default=None, help="default: all domains")
    ap.add_argument("--method", default="bm25", choices=["bm25", "tfidf"])
    ap.add_argument("--k1", type=float, default=1.5)
    ap.add_argument("--b", type=float, default=0.75)
    ap.add_argument("--no-stop", action="store_true")
    ap.add_argument("--no-stem", action="store_true")
    ap.add_argument("--strip-urls", action="store_true")
    ap.add_argument("--strip-html", action="store_true")
    ap.add_argument("--title-only", action="store_true")
    ap.add_argument("--grid", action="store_true", help="tune BM25 settings (use on train, 2-3 domains)")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--k1s", nargs="+", type=float, default=[0.9, 1.5, 2.5])
    ap.add_argument("--bs", nargs="+", type=float, default=[0.4, 0.75, 1.0])
    args = ap.parse_args()

    domains = args.domains or sorted(p.name for p in (Path(args.data) / "track1_tempo").iterdir() if p.is_dir())

    if args.grid:
        grid_search(args, domains)
    else:
        m = evaluate_config(args, domains, args.method, args.k1, args.b,
                            not args.no_stop, not args.no_stem, save=True)
        print(f"MACRO nDCG@10 ({args.method}, {args.split}) = {m:.4f}")


if __name__ == "__main__":
    main()