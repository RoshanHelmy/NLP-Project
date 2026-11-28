"""Fine-tune the dense encoder on (query, positive, BM25 hard negative) triples.
Recipe: 2 epochs, lr 2e-5, batch 8, cap 400 triples per domain per epoch, fp16 autocast."""
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import argparse
import json
import random
import time
import numpy as np
import torch
import torch.nn.functional as F
from transformers import get_linear_schedule_with_warmup
from sentence_transformers import SentenceTransformer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--triples", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="sentence-transformers/all-mpnet-base-v2")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--cap", type=int, default=400)
    ap.add_argument("--scale", type=float, default=20.0)
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--no-hard-neg", action="store_true", help="in-batch negatives only (ablation)")
    a = ap.parse_args()
    hard_neg = not a.no_hard_neg

    random.seed(a.seed); np.random.seed(a.seed)
    torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    triples = json.load(open(a.triples))
    if hard_neg:
        triples = [t for t in triples if t["negs"]]

    m = SentenceTransformer(a.model, device="cuda")
    m.max_seq_length = a.max_len
    m.train()
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=0.01)
    by_dom = {}
    for t in triples:
        by_dom.setdefault(t["domain"], []).append(t)
    per_epoch = sum(min(len(v), a.cap) for v in by_dom.values()) // a.bs
    total = per_epoch * a.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)
    scaler = torch.amp.GradScaler("cuda")
    bs = a.bs

    def emb(texts):
        prep = m.tokenize(texts)
        feats = {k: (v.to("cuda") if torch.is_tensor(v) else v) for k, v in prep.items()}
        return F.normalize(m(feats)["sentence_embedding"], dim=-1)

    step, run_loss, t0 = 0, 0.0, time.time()
    for ep in range(a.epochs):
        pool = []
        for v in by_dom.values():
            pool += random.sample(v, min(len(v), a.cap))
        random.shuffle(pool)
        for i in range(0, len(pool) - bs + 1, bs):
            b = pool[i:i + bs]
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                q = emb([t["query"] for t in b])
                cands = [emb([t["pos"] for t in b])]
                if hard_neg:
                    cands.append(emb([random.choice(t["negs"]) for t in b]))
            C = torch.cat(cands, 0)
            S = (q.float() @ C.float().T) * a.scale
            keys = [(t["domain"], t["qid"]) for t in b]
            same = torch.tensor([[keys[x] == keys[y] and x != y for y in range(bs)] for x in range(bs)],
                                device="cuda")
            S[:, :bs] = S[:, :bs].masked_fill(same, -1e4)   # other positives of the same query are not negatives
            loss = F.cross_entropy(S, torch.arange(bs, device="cuda"))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            step += 1; run_loss += loss.item()
            if step % 20 == 0:
                print(f"ep {ep} step {step}/{total} loss {run_loss / 20:.3f} ({time.time() - t0:.0f}s)", flush=True)
                run_loss = 0.0
    m.eval(); m.half()
    m.save(a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
