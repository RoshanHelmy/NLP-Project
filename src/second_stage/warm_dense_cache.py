"""Memory-safe, resumable build of the dense corpus-embedding cache for ONE big domain.
Writes the SAME file that first_stage_retrieve.corpus_embeddings would, so the normal
pipeline finds it and skips encoding. Documents are cut to --max-chars (the encoder only
reads 384 tokens anyway) and encoded in chunks that are saved to the cache dir."""
import argparse, gc, os, shutil, sys, time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # src/
import first_stage_retrieve as R
from data_utils import DOC_ID_KEYS, DOC_TEXT_KEYS, clean, pick, read_jsonl


def rss_mb():
    with open("/proc/self/status") as f:
        for ln in f:
            if ln.startswith("VmRSS"):
                return int(ln.split()[1]) / 1024
    return -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--domain", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--chunk", type=int, default=4000, help="documents per saved chunk")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--raw-chars", type=int, default=40000, help="cut raw text before cleaning")
    ap.add_argument("--max-chars", type=int, default=5000, help="cut cleaned text before encoding")
    a = ap.parse_args()

    path = Path(a.data) / "track1_tempo" / a.domain / "documents.jsonl"
    ids = [str(pick(r, DOC_ID_KEYS, "document id")) for r in read_jsonl(path)]
    key = R._key(ids)
    final = f"{a.cache_dir}/{Path(R.BASE_MODEL).name}_{R.MAX_LEN}_{key}.npy"
    print(f"{a.domain}: {len(ids)} docs | target cache: {final}", flush=True)
    if os.path.exists(final):
        print("cache already exists, nothing to do", flush=True)
        return

    chunk_dir = f"{a.cache_dir}/_chunks_{a.domain}_{key}"
    os.makedirs(chunk_dir, exist_ok=True)
    n_chunks = (len(ids) + a.chunk - 1) // a.chunk
    state = {"model": None}
    t0 = time.time()

    def flush(i, texts):
        cp = f"{chunk_dir}/chunk_{i:05d}.npy"
        if os.path.exists(cp):
            return                                   # resume: chunk already saved
        if state["model"] is None:
            state["model"] = R.load_encoder()
        emb = state["model"].encode(texts, batch_size=a.batch_size, convert_to_numpy=True,
                                    normalize_embeddings=True, show_progress_bar=False)
        tmp = f"{chunk_dir}/tmp_{i:05d}.npy"
        np.save(tmp, emb.astype(np.float16))
        os.replace(tmp, cp)
        del emb
        gc.collect(); torch.cuda.empty_cache()
        print(f"chunk {i + 1}/{n_chunks} saved | RAM {rss_mb():.0f} MB | {time.time() - t0:.0f}s",
              flush=True)

    buf, i = [], 0
    for r in read_jsonl(path):
        raw = str(pick(r, DOC_TEXT_KEYS, "document text"))[:a.raw_chars]
        buf.append(clean(raw, False, True)[:a.max_chars])
        if len(buf) == a.chunk:
            flush(i, buf); buf, i = [], i + 1
    if buf:
        flush(i, buf)

    parts = [np.load(f"{chunk_dir}/chunk_{j:05d}.npy") for j in range(n_chunks)]
    emb = np.concatenate(parts)
    assert emb.shape[0] == len(ids), (emb.shape, len(ids))
    tmp = final[:-4] + ".tmp.npy"
    np.save(tmp, emb)
    os.replace(tmp, final)
    shutil.rmtree(chunk_dir)
    print(f"DONE: wrote {final} shape={emb.shape}", flush=True)


if __name__ == "__main__":
    main()
