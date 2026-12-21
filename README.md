# RETECO Sub-track 1a: two-stage hybrid retrieval and reranking

**Team Error List (02-24-03403)** | SemEval-2027 Task 1 (RETECO), sub-track 1a (temporal retrieval)

| Member | ID |
| --- | --- |
| Roshan Mohamed Helmy | 23012096 |
| Habiba Mohsen Elemary | 23012109 |
| Yomna Ahmed Hussein | 23011023 |
| Ziad Yakout Ibrahim | 23012100 |

Given a long Stack Exchange question, the system ranks the passages of that question's domain corpus. The official metric is nDCG@10, macro-averaged over the 13 domains of Track 1.

The system is a cascade: **BM25 + a fine-tuned dense encoder (weighted RRF)** produces 1,000 candidates, and a **fine-tuned MiniLM cross-encoder** rescores the top 100. Its z-normalised scores are interpolated with the first-stage scores.

## Results (development set, 13 domains, macro nDCG@10)

| System | nDCG@10 |
| --- | ---: |
| Official BM25 baseline (organizers) | 0.1147 |
| Our BM25 (k1=1.5, b=0.75, HTML stripped) | 0.2049 |
| Stage 1: BM25 + zero-shot all-mpnet-base-v2 (RRF) | 0.3085 |
| Stage 1 + zero-shot MiniLM, fused (max mode, alpha 0.5) | 0.3335 |
| Stage 1 + fine-tuned MiniLM, fused (alpha 0.5) | 0.3644 |
| Fine-tuned stage 1 (BM25 + fine-tuned mpnet, RRF) | 0.3396 |
| **Fine-tuned stage 1 + fine-tuned MiniLM, fused (alpha 0.5)** | **0.3789** |

Selection of alpha and of the reranker checkpoint was done on the development set, so the development scores of the final system are optimistic. Train-split baseline numbers are in `baseline_results.md`.

## Repository layout

```
src/
  data_utils.py            data loading and cleaning (HTML stripping)
  baselines.py             TF-IDF and BM25 baselines, BM25 parameter grid
  eval_harness.py          first-stage reference row and experiment log
  first_stage_retrieve.py  BM25 + dense encoder + weighted RRF
  first_stage_eval.py      first-stage evaluation, writes TREC run files
  first_stage_triples.py   hard-negative triples for the dense encoder
  first_stage_finetune.py  dense encoder fine-tuning
  query_variants.py        query-side variants (title repetition, truncation, guidance fields)
  second_stage/
    warm_dense_cache.py    memory-safe corpus embeddings for very large domains
    zero_shot.py           cross-encoder reranking of a first-stage run
    build_pairs.py         reranker training pairs
    finetune.py            reranker fine-tuning
    fuse.py                z-score interpolation of stage 1 and reranker
results/                   metrics and logs of the runs reported in the paper
*.ipynb                   Colab notebooks used for the original runs (not needed to reproduce)
baseline_results.md       baseline tables (train and dev)
inspect_data.py           prints the fields of the data files
```

## 1. Environment

* Python 3.10 or newer.
* An NVIDIA GPU with CUDA is **required** for every dense-encoder and reranker step (the code loads models on `cuda`). The reported runs used a Google Colab **T4 (15 GB)** with 12 GB of CPU memory. The BM25 and TF-IDF baselines need no GPU.
* About 10 GB of free disk space for the data and embedding caches.

```bash
git clone https://github.com/RoshanHelmy/NLP-Project.git
cd NLP-Project
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If the organizers' starter kit installed `pytrec_eval` in the same environment, run `pip uninstall pytrec_eval` first. It provides the same module name as `pytrec-eval-terrier`.

In Colab, run the commands below with a leading `!` and install the requirements once per runtime.

## 2. Data

RETECO version 1.1 (about 3.2 GB) from Hugging Face, placed next to the code:

```bash
hf download DataScience-UIBK/RETECO-SemEval2027 --repo-type dataset --local-dir reteco_data
```

The data is not part of this repository. The corpus and question text are CC BY-SA 4.0, the annotations CC BY 4.0. Only the organizers' corpus is used for retrieval, and gold ids and gold answers are never used as model input.

All commands below run from the repository root and write to `cache/`, `runs/`, `ft/` and `results/`. The first three are ignored by git.

## 3. Reproducing the results

Dev numbers are macro nDCG@10 over the 13 domains. GPU runs may differ from the expected value in the third or fourth decimal.

### 3.1 Baselines (CPU, a few minutes each)

```bash
python src/baselines.py --data reteco_data --method bm25  --split train --strip-html   # 0.1914
python src/baselines.py --data reteco_data --method bm25  --split dev   --strip-html   # 0.2049 (dev, final lexical system)
python src/baselines.py --data reteco_data --method bm25  --split train                # 0.1703 (no HTML stripping)
python src/baselines.py --data reteco_data --method bm25  --split train --k1 0.9 --b 0.4   # 0.1005 (official parameters)
python src/baselines.py --data reteco_data --method tfidf --split train                # 0.1512
python src/baselines.py --data reteco_data --method tfidf --split train --strip-html   # 0.1559
```

BM25 parameter grid and preprocessing ablations (four domains, train split; the reference score is 0.2456):

```bash
python src/baselines.py --data reteco_data --grid --split train --domains hsm politics cardano genealogy
python src/baselines.py --data reteco_data --method bm25 --split train --domains hsm politics cardano genealogy --strip-html   # 0.2677
```

The organizers' own BM25 (0.1075 train, 0.1147 dev) comes from their starter kit: `git clone https://github.com/DataScienceUIBK/RETECO.git`, then `python -X utf8 RETECO/starter_kit/official_baseline.py --data reteco_data --out official_baseline --splits dev`.

First-stage reference row (BM25, train split, law/quant/cardano/workplace, seed 42; expected macro nDCG@10 0.1889):

```bash
RETECO_DATA=reteco_data python src/eval_harness.py
```

### 3.2 First stage, zero-shot hybrid (GPU)

The two largest domains contain extremely long documents (hsm has documents of more than 44 million characters) and exhaust 12 GB of memory with the stock encoder. Build their embedding caches first:

```bash
python src/second_stage/warm_dense_cache.py --data reteco_data --domain hsm     --cache-dir cache
python src/second_stage/warm_dense_cache.py --data reteco_data --domain history --cache-dir cache
```

Then run BM25, dense and hybrid retrieval per domain, for dev and for train. Train runs are needed to build the reranker's training pairs. Run files are written as `runs/<split>/fs_base_<split>_<domain>.trec`.

```bash
for split in dev train; do
  for d in $(ls reteco_data/track1_tempo); do
    python src/first_stage_eval.py --data reteco_data --cache-dir cache --split $split \
      --domains $d --tag fs_base --trec-dir runs/$split
  done
done
```

(PowerShell: `foreach ($d in Get-ChildItem reteco_data/track1_tempo -Name) { ... }`.) The 13-domain stage-1 score (0.3085) is printed in the next step as `stage1`.

### 3.3 Zero-shot reranker and fusion (GPU, about 17 minutes for both modes)

```bash
python src/second_stage/zero_shot.py --data reteco_data --subtrack 1a --split dev \
  --run 'runs/dev/fs_base_dev_*.trec' --topk 100 --mode first --tag zs_first   # reranker alone: 0.2724
python src/second_stage/zero_shot.py --data reteco_data --subtrack 1a --split dev \
  --run 'runs/dev/fs_base_dev_*.trec' --topk 100 --mode max   --tag zs_max     # reranker alone: 0.2774
python src/second_stage/fuse.py --data reteco_data --split dev \
  --stage1 'runs/dev/fs_base_dev_*.trec' \
  --rerank results/second_stage/run_1a_dev_zs_max.trec --tag fused_zsmax --alpha 0.5   # 0.3335
```

Each run writes `run_1a_dev_<tag>.trec` and `metrics_1a_dev_<tag>.json` under `results/second_stage/`. Leave out `--alpha` in `fuse.py` to sweep alpha.

### 3.4 Fine-tuned reranker (GPU, training takes a few minutes)

```bash
python src/second_stage/build_pairs.py --data reteco_data --runs runs/train --out ft/pairs_train.jsonl
python src/second_stage/finetune.py --pairs ft/pairs_train.jsonl --out ft/minilm_ft_v1      # seed 13
python src/second_stage/zero_shot.py --data reteco_data --subtrack 1a --split dev \
  --run 'runs/dev/fs_base_dev_*.trec' --topk 100 --mode first --query-words 128 \
  --model ft/minilm_ft_v1 --tag ft1                                                         # reranker alone: 0.2450
python src/second_stage/fuse.py --data reteco_data --split dev \
  --stage1 'runs/dev/fs_base_dev_*.trec' \
  --rerank results/second_stage/run_1a_dev_ft1.trec --tag fused_ft1 --alpha 0.5             # 0.3644
```

### 3.5 Fine-tuned first stage and the full pipeline (GPU)

Triples are built from the training split without the held-out queries in `results/first_stage/holdout_queries.json` (28 queries in law, quant, cardano and workplace). The reported model is the seed-43 run. The other seeds are 42 and 44.

```bash
python src/first_stage_triples.py --data reteco_data \
  --holdout results/first_stage/holdout_queries.json --out ft/triples.json
python src/first_stage_finetune.py --triples ft/triples.json --out ft/mpnet_ft_s43 --seed 43

# held-out check (law, quant, cardano, workplace)
python src/first_stage_eval.py --data reteco_data --cache-dir cache --split train \
  --holdout results/first_stage/holdout_queries.json --domains law quant cardano workplace \
  --model ft/mpnet_ft_s43 --tag holdout_ft_s43
```

Dev run files of the fine-tuned hybrid (hsm is too large for 12 GB with the fine-tuned encoder, so it reuses the base run):

```bash
mkdir -p runs/dev_ft
for d in $(ls reteco_data/track1_tempo | grep -v '^hsm$'); do
  python src/first_stage_eval.py --data reteco_data --cache-dir cache --split dev --domains $d \
    --model ft/mpnet_ft_s43 --tag fs_ft_s43 --trec-dir runs/dev_ft
done
cp runs/dev/fs_base_dev_hsm.trec runs/dev_ft/fs_ft_s43_dev_hsm.trec

python src/second_stage/zero_shot.py --data reteco_data --subtrack 1a --split dev \
  --run 'runs/dev_ft/fs_ft_s43_dev_*.trec' --topk 100 --mode first --query-words 128 \
  --model ft/minilm_ft_v1 --tag ft1_s1                       # stage 1: 0.3396, reranker alone: 0.2416
python src/second_stage/fuse.py --data reteco_data --split dev \
  --stage1 'runs/dev_ft/fs_ft_s43_dev_*.trec' \
  --rerank results/second_stage/run_1a_dev_ft1_s1.trec --tag fused_ft1_s1 --alpha 0.5       # 0.3789
```

### 3.6 Query-side experiments

```bash
python src/query_variants.py --data reteco_data --split dev --out results/query_handling
python src/first_stage_eval.py --data reteco_data --cache-dir cache --split dev --domains law \
  --queries results/query_handling/queries_dev_title2.json --qtag _title2 \
  --tag q_title2 --per-query-out results/query_handling/pq_title2_law.json
```

`query_variants.py` writes `queries_dev_<variant>.json` for `orig`, `title2`, `trunc`, `g_sum`, `g_time` and `g_all` and reads only non-gold fields of the guidance files. Repeat the second command for each variant and domain. The reranker query formats (`rr_queries_dev_*.json`) are passed to `zero_shot.py` with `--queries`. Saved per-query results are in `results/query_handling/`.

## 4. Seeds and determinism

* BM25 and TF-IDF are deterministic.
* Dense fine-tuning uses seeds 42, 43 and 44 (`--seed`). The reranker pairs and fine-tuning use seed 13. Triple building uses seed 42.
* GPU kernels with fp16 are not bitwise deterministic. Expect differences in the last decimals.

## 5. External models and tools

All were used as released by their authors and are cited in the paper: `sentence-transformers/all-mpnet-base-v2` (dense encoder), `cross-encoder/ms-marco-MiniLM-L-6-v2` (reranker), `BAAI/bge-reranker-base` (one ablation only), `bm25s`, PyStemmer, scikit-learn, `pytrec_eval`, sentence-transformers, Hugging Face Transformers.

## 6. Declaration of AI-tool use

AI assistants (Claude, Anthropic) were used by team members for coding help and debugging and for drafting and editing documentation and the paper. All experiments were run by the team, who take responsibility for the content and can explain every component.

## 7. Individual contribution statement

| Member | Code and models | Experiments |
| --- | --- | --- |
| Yomna Ahmed Hussein (23011023) | Shared data loading and cleaning module (HTML stripping); TF-IDF and BM25 baseline implementations; reproduction of the organizers' BM25 baseline | BM25 k1/b grid; stopword, stemming, HTML-stripping and title-only ablations; comparison with TF-IDF; the lexical reference (0.2049 dev) used by later components |
| Roshan Mohamed Helmy (23012096) | First-stage hybrid retriever: hard-negative triple builder, contrastive fine-tuning of the dense encoder, weighted RRF fusion; integration of the fine-tuned first stage into the two-stage pipeline | Zero-shot and fine-tuned dense and hybrid comparison; three-seed fine-tuning runs; held-out split used for model selection; pipeline run with the fine-tuned first stage (0.3789 dev) |
| Habiba Mohsen Elemary (23012109) | Second-stage pipeline: long-document-robust embedding cache builder, cross-encoder reranking (first and max modes), z-score fusion, training-pair builder and fine-tuning script | Zero-shot versus fine-tuned reranker comparison; fusion-weight sweep; query-length ablation; larger-reranker comparison; hard-negative mining for reranker training |
| Ziad Yakout Ibrahim (23012100) | Query-side processing (context handling): query-variant builder covering title repetition, truncation and guidance-field text for both stages | Query-variant experiments for the first stage; reranker query-format experiments (title only, title plus 60 words, summary plus title) and reranker retraining on the shortened format |
