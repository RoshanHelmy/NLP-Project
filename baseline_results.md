# Baseline results (RETECO 1a, macro nDCG@10 over 13 domains)

| System | Train | Dev |
| --- | ---: | ---: |
| Official BM25 (Lucene, k1=0.9, b=0.4) | 0.1075 | 0.1147 |
| Our BM25, official parameters (k1=0.9, b=0.4) | 0.1005 | not run |
| TF-IDF (scikit-learn, sublinear tf, English stopwords) | 0.1512 | not run |
| TF-IDF + strip-html | 0.1559 | not run |
| Our BM25, k1=1.5, b=0.75 | 0.1703 | not run |
| **Our BM25, k1=1.5, b=0.75 + strip-html (final)** | **0.1914** | **0.2049** |

Final config: bm25s, k1=1.5, b=0.75, English stopwords on, stemming on, --strip-html, full query text.

## Ablations (4 domains only: hsm, politics, cardano, genealogy; train; reference 0.2456)
| Change | Macro nDCG@10 |
| --- | ---: |
| k1 0.9 to 2.5 at b=0.75 | 0.2408 to 0.2456 (little effect) |
| b=0.4 vs 0.75 vs 1.0 (k1=0.9) | 0.1976 / 0.2450 / 0.2316 |
| no stopword removal | 0.2466 |
| no stemming | 0.2368 |
| strip-html | 0.2677 |
| title-only query | 0.2006 |
| strip-html + title-only | 0.2038 |

Dev was run once, after the configuration was chosen on train.