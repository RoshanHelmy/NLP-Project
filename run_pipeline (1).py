#!/usr/bin/env python3
"""Run the whole RETECO 1a pipeline of this repo with one command.

Pipeline (each step calls the repo's own scripts, in this order):

  check           verify data, packages and GPU                     (always runs)
  warm_cache      memory-safe dense cache for the huge domains      [GPU]  src/second_stage/warm_dense_cache.py
  s1_train_runs   first-stage runs on TRAIN with the stock encoder  [GPU]  src/first_stage_eval.py  (tag fs_base)
  s1_triples      encoder fine-tuning triples from TRAIN            [CPU]  src/first_stage_triples.py
  s1_finetune     fine-tune the dense encoder (all-mpnet-base-v2)   [GPU]  src/first_stage_finetune.py
  s1_dev_runs     first-stage runs on DEV with the tuned encoder    [GPU]  src/first_stage_eval.py  (tag fs_A5_s43)
  rr_pairs        reranker training pairs from the train runs       [CPU]  src/second_stage/build_pairs.py
  rr_finetune     fine-tune the MiniLM cross-encoder                [GPU]  src/second_stage/finetune.py
  rr_dev          rerank the dev candidates                         [GPU*] src/second_stage/zero_shot.py
  fuse            z-score fusion of stage 1 and reranker (alpha .5) [CPU]  src/second_stage/fuse.py
  query_variants  (optional, not in the default run) query variants src/query_variants.py

Every step is resumable: a step whose output already exists is skipped (use --force to redo it).
Everything is written under --work, so the repo itself stays clean.
Final run file: <work>/results/run_1a_dev_fused_ft1.trec     (* rr_dev works on CPU, but is slow)

Examples:
  python run_pipeline.py --data reteco_data --download          # first run: fetch data, run everything
  python run_pipeline.py --data reteco_data                     # re-run / resume
  python run_pipeline.py --dry-run                              # print every command, run nothing
  python run_pipeline.py --stages rr_dev fuse                   # only some steps
  python run_pipeline.py --stages s1_dev_runs --force           # redo one step
"""
import argparse
import glob
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent
SRC = REPO / "src"
HF_DATASET = "DataScience-UIBK/RETECO-SemEval2027"
T1 = ["bitcoin", "cardano", "economics", "genealogy", "history", "hsm", "iota",
      "law", "monero", "politics", "quant", "travel", "workplace"]
BIG_DOMAINS = ["hsm", "history"]          # documents up to ~44M characters; need the memory-safe cache build
BASE_TAG, FT_TAG = "fs_base", "fs_A5_s43"  # run-file tags; build_pairs/fuse expect exactly these name patterns
ENC_SEED = 43                              # the seed used for the reported fine-tuned encoder (script_A4_s43)

STAGES = ["check", "warm_cache", "s1_train_runs", "s1_triples", "s1_finetune", "s1_dev_runs",
          "rr_pairs", "rr_finetune", "rr_dev", "fuse"]
OPTIONAL_STAGES = ["query_variants"]
GPU_STAGES = {"warm_cache", "s1_train_runs", "s1_finetune", "s1_dev_runs", "rr_finetune"}
REQUIRED_PKGS = {"numpy": "numpy", "bm25s": "bm25s", "Stemmer": "PyStemmer", "pytrec_eval": "pytrec-eval-terrier",
                 "sentence_transformers": "sentence-transformers", "transformers": "transformers",
                 "torch": "torch", "tqdm": "tqdm", "huggingface_hub": "huggingface_hub"}


class StageError(RuntimeError):
    pass


class Ctx:
    """All paths and options, derived once from the command line."""

    def __init__(self, a):
        self.a = a
        self.data = Path(a.data).resolve()
        self.work = Path(a.work).resolve()
        self.cache, self.logs = self.work / "cache", self.work / "logs"
        self.runs_train, self.runs_dev = self.work / "runs" / "train", self.work / "runs" / "dev"
        self.models, self.results = self.work / "models", self.work / "results"
        self.triples = self.work / "train_triples.json"
        self.pairs = self.work / "pairs_train.jsonl"
        self.enc = self.models / f"mpnet_ft_s{ENC_SEED}"
        self.rer = self.models / "minilm_ft_v1"
        self.holdout = REPO / "results" / "first_stage" / "holdout_queries.json"
        self.s1_glob = str(self.runs_dev / f"{FT_TAG}_dev_*.trec")
        self.rr_run = self.results / "run_1a_dev_ft1.trec"
        self.final = self.results / "run_1a_dev_fused_ft1.trec"
        self.domains = self._domains()

    def _domains(self):
        root = self.data / "track1_tempo"
        found = sorted(p.name for p in root.iterdir() if p.is_dir()) if root.is_dir() else []
        if self.a.domains:
            return list(self.a.domains)
        # smallest corpus first, like the original notebook driver (big ones last)
        return sorted(found, key=lambda d: (root / d / "documents.jsonl").stat().st_size
                      if (root / d / "documents.jsonl").exists() else 0)


def py(script, *args):
    return [sys.executable, str(script)] + [str(x) for x in args]


def run_cmd(ctx, cmd, log_name=None):
    print("  $ " + " ".join(cmd), flush=True)
    if ctx.a.dry_run:
        return
    env = dict(os.environ, JAX_PLATFORMS="cpu", PYTHONUNBUFFERED="1")  # keep JAX off the GPU (as the repo does)
    rc = subprocess.run(cmd, cwd=REPO, env=env).returncode
    if rc != 0:
        raise StageError(f"command failed with exit code {rc}: {' '.join(cmd)}")


def n_lines(path):
    with open(path, encoding="utf-8") as f:
        return sum(1 for ln in f if ln.strip())


def n_trec_queries(path):
    if not os.path.exists(path):
        return 0
    with open(path, encoding="utf-8") as f:
        return len({ln.split()[0] for ln in f if ln.strip()})


def have_gpu():
    try:
        return subprocess.run(["nvidia-smi", "-L"], capture_output=True).returncode == 0
    except FileNotFoundError:
        return False


# ----------------------------------------------------------------------------------------------- stages
def st_check(ctx):
    a = ctx.a
    root = ctx.data / "track1_tempo"
    if not root.is_dir():
        if a.download and not a.dry_run:
            print(f"  downloading {HF_DATASET} (about 3.2 GB) into {ctx.data} ...", flush=True)
            from huggingface_hub import snapshot_download
            snapshot_download(repo_id=HF_DATASET, repo_type="dataset", local_dir=str(ctx.data))
        elif a.download:
            print(f"  [dry-run] would download {HF_DATASET} into {ctx.data}")
        else:
            raise StageError(f"{root} not found. Re-run with --download, or run:\n"
                             f"  hf download {HF_DATASET} --repo-type dataset --local-dir {a.data}")
        ctx.domains = ctx._domains()
    missing = [d for d in ctx.domains if not (ctx.data / "track1_tempo" / d / "documents.jsonl").exists()]
    if missing and not a.dry_run:
        raise StageError(f"missing documents.jsonl for domains: {missing}")
    if not a.domains and len(ctx.domains) != 13 and not a.dry_run:
        print(f"  [warn] expected 13 domains in track1_tempo, found {len(ctx.domains)}")
    print(f"  data ok: {len(ctx.domains)} domains")
    if not ctx.holdout.exists():
        raise StageError(f"{ctx.holdout} not found (it is part of the repo, check your checkout)")
    pkgs = [pip for mod, pip in REQUIRED_PKGS.items() if importlib.util.find_spec(mod) is None]
    if pkgs:
        msg = f"missing Python packages: {pkgs}. Install with: pip install -r requirements-pipeline.txt"
        if a.dry_run:
            print("  [warn] " + msg)
        else:
            raise StageError(msg)
    needs_gpu = sorted(set(a.stages) & GPU_STAGES)
    if needs_gpu and not have_gpu():
        msg = f"no NVIDIA GPU found (nvidia-smi failed), but these steps need one: {needs_gpu}"
        if a.dry_run:
            print("  [warn] " + msg)
        else:
            raise StageError(msg)
    print("  packages and GPU ok" if not (pkgs or (needs_gpu and not have_gpu())) else "  (dry run: continuing)")


def st_warm_cache(ctx):
    for dom in [d for d in BIG_DOMAINS if d in ctx.domains]:
        run_cmd(ctx, py(SRC / "second_stage" / "warm_dense_cache.py", "--data", ctx.data, "--domain", dom,
                        "--cache-dir", ctx.cache))


def _s1_runs(ctx, split, tag, trec_dir, model=None, queries=None):
    trec_dir.mkdir(parents=True, exist_ok=True)
    for dom in ctx.domains:
        out = trec_dir / f"{tag}_{split}_{dom}.trec"
        want = n_lines(ctx.data / "track1_tempo" / dom / f"examples_{split}.jsonl") if not ctx.a.dry_run else -1
        if not ctx.a.force and want > 0 and n_trec_queries(out) >= want:
            print(f"  [skip] {dom}: {out.name} complete")
            continue
        cmd = py(SRC / "first_stage_eval.py", "--data", ctx.data, "--split", split, "--domains", dom,
                 "--cache-dir", ctx.cache, "--methods", "hybrid", "--tag", tag,
                 "--trec-dir", trec_dir, "--log", ctx.logs / "first_stage_runs.jsonl")
        if model:
            cmd += ["--model", model]
        if queries:
            cmd += ["--queries", queries]
        print(f"  == {dom} ({split})")
        run_cmd(ctx, cmd)


def st_s1_train_runs(ctx):
    # Deliberately the STOCK encoder: the fine-tuned one was trained on these train queries,
    # so its train candidates would be too easy to give the reranker useful hard negatives.
    _s1_runs(ctx, "train", BASE_TAG, ctx.runs_train)


def st_s1_triples(ctx):
    if ctx.triples.exists() and not ctx.a.force:
        return print(f"  [skip] {ctx.triples.name} exists")
    ctx.work.mkdir(parents=True, exist_ok=True)
    run_cmd(ctx, py(SRC / "first_stage_triples.py", "--data", ctx.data, "--holdout", ctx.holdout,
                    "--out", ctx.triples))


def st_s1_finetune(ctx):
    if (ctx.enc / "modules.json").exists() and not ctx.a.force:
        return print(f"  [skip] encoder already fine-tuned: {ctx.enc}")
    run_cmd(ctx, py(SRC / "first_stage_finetune.py", "--triples", ctx.triples, "--out", ctx.enc,
                    "--seed", ENC_SEED))


def st_s1_dev_runs(ctx):
    _s1_runs(ctx, "dev", FT_TAG, ctx.runs_dev, model=str(ctx.enc), queries=ctx.a.s1_queries)


def st_rr_pairs(ctx):
    if ctx.pairs.exists() and not ctx.a.force:
        return print(f"  [skip] {ctx.pairs.name} exists")
    ctx.work.mkdir(parents=True, exist_ok=True)
    run_cmd(ctx, py(SRC / "second_stage" / "build_pairs.py", "--data", ctx.data, "--runs", ctx.runs_train,
                    "--out", ctx.pairs))


def st_rr_finetune(ctx):
    if (ctx.rer / "TRAIN_DONE.json").exists() and not ctx.a.force:
        return print(f"  [skip] reranker already fine-tuned: {ctx.rer}")
    run_cmd(ctx, py(SRC / "second_stage" / "finetune.py", "--pairs", ctx.pairs, "--out", ctx.rer))


def st_rr_dev(ctx):
    if ctx.rr_run.exists() and not ctx.a.force:
        return print(f"  [skip] {ctx.rr_run.name} exists")
    cmd = py(SRC / "second_stage" / "zero_shot.py", "--data", ctx.data, "--subtrack", "1a", "--split", "dev",
             "--run", ctx.s1_glob, "--topk", 100, "--mode", "first", "--query-words", 128,
             "--model", ctx.rer, "--tag", "ft1", "--out", ctx.results)
    if ctx.a.domains:
        cmd += ["--domains"] + list(ctx.a.domains)
    if ctx.a.rr_queries:
        cmd += ["--queries", ctx.a.rr_queries]
    run_cmd(ctx, cmd)


def st_fuse(ctx):
    if ctx.final.exists() and not ctx.a.force:
        return print(f"  [skip] {ctx.final.name} exists")
    run_cmd(ctx, py(SRC / "second_stage" / "fuse.py", "--data", ctx.data, "--split", "dev",
                    "--stage1", ctx.s1_glob, "--rerank", ctx.rr_run, "--tag", "fused_ft1",
                    "--alpha", ctx.a.alpha, "--out", ctx.results))


def st_query_variants(ctx):
    run_cmd(ctx, py(SRC / "query_variants.py", "--data", ctx.data, "--split", "dev",
                    "--out", ctx.work / "query_variants"))


FUNCS = {"check": st_check, "warm_cache": st_warm_cache, "s1_train_runs": st_s1_train_runs,
         "s1_triples": st_s1_triples, "s1_finetune": st_s1_finetune, "s1_dev_runs": st_s1_dev_runs,
         "rr_pairs": st_rr_pairs, "rr_finetune": st_rr_finetune, "rr_dev": st_rr_dev, "fuse": st_fuse,
         "query_variants": st_query_variants}


def summary(ctx):
    m, f = ctx.results / "metrics_1a_dev_ft1.json", ctx.results / "fusion_1a_dev_fused_ft1.json"
    print("\n== Results (dev, macro nDCG@10) ==")
    if m.exists():
        j = json.load(open(m))
        print(f"  stage 1 (hybrid, tuned encoder): {j['stage1']['ndcg10_macro']:.4f}")
        print(f"  fine-tuned reranker alone      : {j['reranked']['ndcg10_macro']:.4f}")
    if f.exists():
        j = json.load(open(f))
        sw = {float(k): v for k, v in j["sweep"].items()}
        print(f"  fused, alpha={ctx.a.alpha}              : {sw.get(ctx.a.alpha, float('nan')):.4f}"
              f"   (best alpha in sweep: {j['best_alpha']} -> {sw[j['best_alpha']]:.4f})")
    if ctx.final.exists():
        print(f"\n  FINAL RUN FILE: {ctx.final}")
    print("  reference in the repo (results/pipeline/fusion_1a_dev_fused_ft1_s1A5.json): fused 0.3789")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="reteco_data", help="folder that contains track1_tempo/ (default: reteco_data)")
    ap.add_argument("--work", default="pipeline_work", help="where caches, runs, models and results go")
    ap.add_argument("--stages", nargs="+", choices=STAGES + OPTIONAL_STAGES, default=None,
                    help="default: all steps in order (use --list-stages to see them)")
    ap.add_argument("--skip", nargs="+", choices=STAGES, default=[], help="steps to leave out")
    ap.add_argument("--domains", nargs="*", default=None, help="restrict to some domains (default: all 13)")
    ap.add_argument("--alpha", type=float, default=0.5, help="fusion weight of the reranker (default 0.5)")
    ap.add_argument("--s1-queries", default=None, help="optional json qid->text overriding the dev query text in stage 1")
    ap.add_argument("--rr-queries", default=None, help="optional json qid->text for the reranker (query handling)")
    ap.add_argument("--download", action="store_true", help="download the dataset from Hugging Face if missing (~3.2 GB)")
    ap.add_argument("--force", action="store_true", help="redo the selected steps even if their output exists")
    ap.add_argument("--dry-run", action="store_true", help="print the commands without running anything")
    ap.add_argument("--list-stages", action="store_true")
    a = ap.parse_args()

    if a.list_stages:
        print("\n".join(f"{s:15s}{'GPU' if s in GPU_STAGES else ''}" for s in STAGES + OPTIONAL_STAGES))
        return 0
    a.stages = [s for s in (a.stages or STAGES) if s not in a.skip]
    if "check" not in a.stages and not a.dry_run:
        a.stages = ["check"] + a.stages   # cheap, and every other step relies on it
    ctx = Ctx(a)
    print(f"data={ctx.data}\nwork={ctx.work}\nsteps: {' > '.join(a.stages)}" + ("   [DRY RUN]" if a.dry_run else ""))
    t_all = time.time()
    for s in STAGES + OPTIONAL_STAGES:      # fixed order regardless of how --stages was typed
        if s not in a.stages:
            continue
        print(f"\n== {s} ==", flush=True)
        t0 = time.time()
        try:
            FUNCS[s](ctx)
        except StageError as e:
            print(f"\nERROR in step '{s}': {e}\nFix the problem and run the same command again: finished steps are skipped.")
            return 1
        print(f"  ({time.time() - t0:.0f}s)")
    if not a.dry_run:
        summary(ctx)
    print(f"\nDone in {(time.time() - t_all) / 60:.1f} min.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
