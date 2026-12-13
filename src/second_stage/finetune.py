"""Fine-tune a cross-encoder on (query, doc, label) pairs with BCE loss."""
import argparse, json, os, random, time
import torch
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--base-model", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()

    random.seed(a.seed)
    marker = os.path.join(a.out, "TRAIN_DONE.json")
    if os.path.exists(marker):
        os.remove(marker)          # a re-run must not look finished until it is
    torch.manual_seed(a.seed)
    rows = []
    with open(a.pairs, encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                rows.append(json.loads(ln))
    n_pos = sum(r["label"] for r in rows)
    n_neg = len(rows) - n_pos
    print(f"pairs={len(rows)} pos={n_pos} neg={n_neg} device=cuda", flush=True)

    tok = AutoTokenizer.from_pretrained(a.base_model)
    model = AutoModelForSequenceClassification.from_pretrained(
        a.base_model, num_labels=1).cuda()
    pos_w = torch.tensor(n_neg / max(n_pos, 1)).cuda()
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    per_ep = (len(rows) + a.batch_size - 1) // a.batch_size
    total = per_ep * a.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)
    scaler = torch.amp.GradScaler("cuda")

    model.train()
    step, run_loss, t0 = 0, 0.0, time.time()
    for ep in range(a.epochs):
        random.shuffle(rows)
        for i in range(0, len(rows), a.batch_size):
            b = rows[i:i + a.batch_size]
            enc = tok([r["query"] for r in b], [r["text"] for r in b],
                      truncation=True, max_length=a.max_len, padding=True,
                      return_tensors="pt").to("cuda")
            y = torch.tensor([float(r["label"]) for r in b]).cuda()
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(**enc).logits.squeeze(-1)
            loss = loss_fn(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            run_loss += loss.item()
            if step % 50 == 0:
                print(f"epoch {ep + 1} step {step}/{total} "
                      f"loss {run_loss / 50:.4f} {time.time() - t0:.0f}s",
                      flush=True)
                run_loss = 0.0
        model.save_pretrained(a.out)
        tok.save_pretrained(a.out)
        print(f"saved epoch {ep + 1} -> {a.out}", flush=True)
    with open(marker, "w") as fh:
        json.dump({"epochs": a.epochs, "pairs": len(rows),
                   "seconds": round(time.time() - t0)}, fh)
    print("TRAIN DONE", flush=True)


if __name__ == "__main__":
    main()
