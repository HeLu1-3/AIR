# Small and Fine-Tuned vs. Big and General

**Advanced Information Retrieval 2026 — Group 05**
Lukas Herk · Samuel Ringl · Felix Walter

> _TODO (final): 2–3 sentence summary of the finished project and its main finding._

We compare sparse retrieval (BM25), a small dense model (all-MiniLM-L6-v2, before and after
fine-tuning on FiQA) and a larger general-purpose embedder (EmbeddingGemma-300M) on financial
question answering, and test whether fusing BM25 with the best dense model via Reciprocal Rank
Fusion improves results further.

**Research questions**
1. Does a dense retrieval model outperform BM25 on FiQA?
2. Can a small model fine-tuned on financial QA pairs beat a bigger general-purpose model? *(main focus)*
3. Does a hybrid (BM25 + best dense model, RRF) improve over its components?

## Deviations from the design document

_TODO: list every change (models, metrics, statistical test, hardware, …) and why._

- Statistical test: paired Student's t-test over per-query scores (ranx), p < 0.05. _(Design document left the test unnamed.)_

## Project structure

| Step | Location |
|---|---|
| Data loading (FiQA corpus, queries, qrels) | [`air/data.py`](air/data.py) |
| Retrievers (BM25, dense bi-encoder) | [`air/retrievers.py`](air/retrievers.py) |
| Retrieval + latency measurement | [`air/retrieve.py`](air/retrieve.py) |
| Fine-tuning MiniLM (MNRL, dev-based model selection) | [`air/finetune.py`](air/finetune.py) |
| Hybrid retrieval (RRF) | [`air/hybrid.py`](air/hybrid.py) |
| Evaluation + significance tests | [`air/evaluate.py`](air/evaluate.py) |
| Plot generation | [`air/plots.py`](air/plots.py) |
| Exploration / error analysis | [`notebooks/`](notebooks/) |
| Shared settings | [`air/config.py`](air/config.py) |

Generated outputs: rankings in [`runs/`](runs/), metric tables and latency in [`results/`](results/),
figures in [`plots/`](plots/). `data/`, `cache/` and `models/` are git-ignored.

## Experimental setup

- **Splits:** fine-tuning uses only *train*, checkpoint selection uses *dev* (nDCG@10 after each epoch),
  and all reported numbers come from a single pass over *test*.
- **Retrieval:** each model indexes/encodes the full corpus once; every test query retrieves its top 100 documents.
- **Metrics:** nDCG@10 (main), Recall@100, MRR@10, and per-query latency (median, p95; measured on one machine for all models).
- **Fine-tuning:** MultipleNegativesRankingLoss with in-batch negatives, batch size 64, lr 2e-5, 3 epochs, no duplicate texts per batch.
- **Fusion:** RRF with k = 60, no training.
- **Seed:** 42.

## Results

_TODO: main table + the most important plots, with interpretation._

![Effectiveness](plots/metrics_test.png)
![Latency](plots/latency_test.png)

All plots: [`plots/`](plots/) · full significance report: [`results/comparison_test.md`](results/comparison_test.md)

## Reproducing the results

```bash
git clone <repo-url> && cd <repo>
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# EmbeddingGemma is gated: accept the license on its Hugging Face page, then
huggingface-cli login

python -m air.data                         # downloads FiQA, prints dataset statistics
python -m air.retrieve --model bm25
python -m air.retrieve --model minilm
python -m air.retrieve --model gemma
python -m air.finetune                     # trains on train, selects on dev
python -m air.retrieve --model minilm-ft
python -m air.hybrid --dense <RQ2 winner>  # e.g. minilm-ft
python -m air.evaluate
python -m air.plots
```

Tested on: _TODO (macOS version, Python version, hardware)._

## Dataset

FiQA-2018 from the BEIR benchmark: 57,638 financial forum answers (corpus), 6,648 questions
(train 5,500 / dev 500 / test 648) and 17,110 relevance judgments. Loaded automatically from
Hugging Face: [BeIR/fiqa](https://huggingface.co/datasets/BeIR/fiqa) and
[BeIR/fiqa-qrels](https://huggingface.co/datasets/BeIR/fiqa-qrels).

## External code, models and data

- FiQA-2018 / BEIR — Thakur et al., *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models*, NeurIPS Datasets & Benchmarks 2021. _TODO: check dataset license on the HF page._
- [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (Apache 2.0)
- [EmbeddingGemma-300M](https://huggingface.co/google/embeddinggemma-300m) (Gemma Terms of Use)
- [sentence-transformers](https://github.com/UKPLab/sentence-transformers), [bm25s](https://github.com/xhluca/bm25s), [ranx](https://github.com/AmenRa/ranx)
- Cormack, Clarke & Büttcher, *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods*, SIGIR 2009.

## Generative AI statement

_TODO: keep this up to date. Example of the level of detail expected:_

- The initial repository scaffold (folder structure, README outline, first versions of the scripts in `air/`)
  was generated with Claude (Anthropic) and then reviewed, tested and modified by the group.
- _Add further uses here (debugging, plotting code, wording of the README, …)._
