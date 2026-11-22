## First-stage retrieval (member 2: [your name])

**Setup.** Python [version]; `pip install -r requirements.txt`.
**Data.** `hf download DataScience-UIBK/RETECO-SemEval2027 --repo-type dataset --local-dir reteco_data` (v1.1, about 3.2 GB).
**Reproduce the reference row** (BM25, train split, law/quant/cardano/workplace; seed 42):
`RETECO_DATA=reteco_data python src/eval_harness.py`
Expected macro: nDCG@10 0.1889, R@10 0.2601, R@100 0.4967, R@1000 0.8069.
**Results log.** `results/first_stage/experiments.jsonl` (one line per experiment). Error-analysis tags: `results/first_stage/miss_tags.json`.
**Notebooks.** `notebooks/01_first_stage_diagnostics.ipynb` (recall analysis and miss tagging).
**AI-assistant use.** [Declare which parts of the code and analysis were done with AI assistance, as the course requires.]
**Contribution (Roshan).** [What you built, which experiments you ran, which components you own.]
