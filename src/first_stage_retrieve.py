"""First-stage retrieval: BM25 + dense encoder + weighted reciprocal-rank fusion (RRF)."""
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")  # keep JAX off the GPU (bm25s may use it for top-k)
import hashlib
import pickle
import numpy as np
import torch
from baselines import bm25_run

BASE_MODEL = "sentence-transformers/all-mpnet-base-v2"
MAX_LEN = 384


def load_encoder(path_or_name=BASE_MODEL, max_len=MAX_LEN):
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(path_or_name, device="cuda")
    m.max_seq_length = max_len
    m.half()
    return m


def _key(items):
    return hashlib.md5(("|".join(items[:5]) + str(len(items))).encode()).hexdigest()[:10]


def encode(model, texts, bs=64):
    return model.encode(texts, batch_size=bs, convert_to_tensor=True,
                        normalize_embeddings=True, show_progress_bar=False)


def corpus_embeddings(model, ids, texts, cache_dir, tag):
    os.makedirs(cache_dir, exist_ok=True)
    path = f"{cache_dir}/{tag}_{MAX_LEN}_{_key(ids)}.npy"
    if os.path.exists(path):
        return torch.from_numpy(np.load(path)).to("cuda")
    emb = encode(model, texts)
    np.save(path, emb.cpu().numpy().astype(np.float16))
    return emb


def dense_run(model, ids, texts, qids, qtexts, cache_dir, tag, k=1000):
    D = corpus_embeddings(model, ids, texts, cache_dir, tag)
    Q = encode(model, qtexts, bs=16)
    run = {}
    for s in range(0, len(qids), 64):
        S = (Q[s:s + 64] @ D.T).float()
        vals, idx = torch.topk(S, k=min(k, len(ids)), dim=1)
        vals, idx = vals.cpu().numpy(), idx.cpu().numpy()
        for r in range(vals.shape[0]):
            run[qids[s + r]] = [(ids[j], float(v)) for j, v in zip(idx[r], vals[r])]
    del D
    return run


def bm25_cached(ids, texts, qids, qtexts, cache_dir, name, k=1000):
    os.makedirs(cache_dir, exist_ok=True)
    path = f"{cache_dir}/bm25_{name}_{_key(ids)}_{_key(qids)}.pkl"
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    run = bm25_run(ids, texts, qids, qtexts, k=k, k1=1.5, b=0.75)
    pickle.dump(run, open(path, "wb"))
    return run


def rrf(runs, weights, k=60, depth=1000):
    fused = {}
    for q in runs[0]:
        sc = {}
        for run, w in zip(runs, weights):
            for rank, (d, _) in enumerate(run[q], 1):
                sc[d] = sc.get(d, 0.0) + w / (k + rank)
        fused[q] = sorted(sc.items(), key=lambda x: -x[1])[:depth]
    return fused
