# Small and Fine-Tuned vs. Big and General

**Advanced Information Retrieval 2026 — Group 05**
Lukas Herk · Samuel Ringl · Felix Walter

> Fine-tuning a small embedding model (MiniLM) on financial questions makes it significantly better (nDCG@10 0.369 to 0.400),
> but a larger general-purpose model (EmbeddingGemma-300M, 0.474) still beats it, at about twice the time per query.
> Both clearly outperform BM25 (0.251), and combining BM25 with a dense model did not improve on the dense model alone.

We compare sparse retrieval (BM25), a small dense model (all-MiniLM-L6-v2, before and after
fine-tuning on FiQA) and a larger general-purpose embedder (EmbeddingGemma-300M) on financial
question answering, and test whether fusing BM25 with the best dense model via Reciprocal Rank
Fusion improves results further.

**Research questions**
1. Does a dense retrieval model outperform BM25 on FiQA?
2. Can a small model fine-tuned on financial QA pairs beat a bigger general-purpose model? *(main focus)*
3. Does a hybrid (BM25 + best dense model, RRF) improve over its components?

## Deviations from the design document

Research questions, dataset, models, metrics and loss are as planned. What we changed or specified later:

- **Statistical test:** paired Student's t-test over per-query scores (ranx), p < 0.05. The design document left the test unnamed.
- **Hyperparameter search:** the design document did not plan one. We compared two batch sizes and three learning rates on
  *dev*, because the first training run improved MiniLM only slightly (nDCG@10 on dev 0.388 to 0.407; selected setting: 0.415).
- **Hybrid:** planned only for BM25 and the better dense model from RQ2 (EmbeddingGemma). We evaluated it for all three dense
  models, to see whether the effect depends on the strength of the dense model.
- **Hardware:** the MacBook Air was planned for evaluation. The final *test* runs and the latency comparison were done on the
  MacBook Pro used for training, because all models had to be measured on one machine.

## Project structure

| Step | Location |
|---|---|
| Data loading (FiQA corpus, queries, qrels) | [`air/data.py`](air/data.py) |
| Retrievers (BM25, dense bi-encoder) | [`air/retrievers.py`](air/retrievers.py) |
| Retrieval + latency measurement | [`air/retrieve.py`](air/retrieve.py) |
| Fine-tuning MiniLM (MNRL, dev-based model selection) | [`air/finetune.py`](air/finetune.py) |
| Hybrid retrieval (RRF) | [`air/hybrid.py`](air/hybrid.py) |
| Latency comparison of all models in one session | [`air/latency.py`](air/latency.py) |
| Evaluation + significance tests | [`air/evaluate.py`](air/evaluate.py) |
| Plot generation | [`air/plots.py`](air/plots.py) |
| Exploration / error analysis | [`notebooks/`](notebooks/) |
| Shared settings | [`air/config.py`](air/config.py) |

Generated outputs: rankings in [`runs/`](runs/), metric tables and latency in [`results/`](results/),
figures in [`plots/`](plots/). `data/`, `cache/` and `models/` are git-ignored.

## Experimental setup

- **Splits:** fine-tuning uses only *train*, checkpoint selection uses *dev* (nDCG@10 after each epoch),
  and we reserve *test* for the final comparison.
- **Retrieval:** each model indexes/encodes the full corpus once; every test query retrieves its top 100 documents.
- **Metrics:** nDCG@10 (main), Recall@100, MRR@10, and per-query latency (median, p95; measured on one machine for all models).
- **Fine-tuning:** MultipleNegativesRankingLoss with in-batch negatives, batch size 128, lr 2e-5, 3 epochs, no duplicate texts per batch.
  Batch size (64, 128) and learning rate (2e-5, 5e-5, 1e-4) were chosen by nDCG@10 on *dev*.
- **Fusion:** RRF with k = 60, no training.
- **Seed:** 42.

## Results

Final results on the 648 *test* questions, which were not used for training or for choosing any setting:

| Model | nDCG@10 | Recall@100 | MRR@10 | Latency (ms) |
|---|---|---|---|---|
| BM25 | 0.251 | 0.559 | 0.307 | 0.5 |
| MiniLM | 0.369 | 0.706 | 0.445 | 7.2 |
| BM25 + MiniLM | 0.361 | 0.705 | 0.434 | 8.1 |
| MiniLM fine-tuned | 0.400 | 0.734 | 0.475 | 7.5 |
| BM25 + MiniLM fine-tuned | 0.374 | 0.728 | 0.447 | 8.2 |
| **EmbeddingGemma** | **0.474** | **0.796** | **0.547** | 14.8 |
| BM25 + EmbeddingGemma | 0.388 | 0.761 | 0.461 | 15.4 |

- **RQ1: yes.** MiniLM significantly outperforms BM25 on all three metrics, even without fine-tuning.
- **RQ2: no.** Fine-tuning significantly improves MiniLM on all three metrics (nDCG@10 0.369 to 0.400), which closes 30%
  of the gap, but EmbeddingGemma stays significantly ahead (0.474). In return, the fine-tuned MiniLM is about twice as fast.
- **RQ3: no.** Fusing BM25 with a dense model never beats that dense model alone. In nDCG@10 the drop is significant for
  the fine-tuned MiniLM and EmbeddingGemma, but not for the original MiniLM.

Significance: paired t-test, p < 0.05. Latency is the median time per query on an Apple M2 Pro, all models measured in one
session on the dev questions ([`results/latency_comparison.json`](results/latency_comparison.json)). The latency plot shows a
single pass over the test questions, so its values differ slightly.

![Effectiveness](plots/metrics_test.png)
![Latency](plots/latency_test.png)

Walkthrough of all experiments: [`notebooks/results.ipynb`](notebooks/results.ipynb) · error analysis:
[`notebooks/error_analysis.ipynb`](notebooks/error_analysis.ipynb) · all plots: [`plots/`](plots/) · full significance
report: [`results/comparison_test.md`](results/comparison_test.md)

### Dev results (used for choosing settings)

| Model | nDCG@10 | Recall@100 | MRR@10 |
|---|---|---|---|
| BM25 | 0.259 | 0.549 | 0.316 |
| MiniLM | 0.388 | 0.720 | 0.453 |
| BM25 + MiniLM | 0.369 | 0.713 | 0.443 |
| MiniLM fine-tuned | 0.415 | 0.735 | 0.484 |
| BM25 + MiniLM fine-tuned | 0.387 | 0.721 | 0.458 |
| **EmbeddingGemma** | **0.496** | **0.812** | **0.569** |
| BM25 + EmbeddingGemma | 0.390 | 0.776 | 0.470 |

The answers to RQ1 to RQ3 are the same on dev; only the Recall@100 gain from fine-tuning is not significant there. Report: [`results/comparison_dev.md`](results/comparison_dev.md)

## Reproducing the results

```bash
git clone https://github.com/HeLu1-3/AIR.git && cd AIR
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# EmbeddingGemma is gated: accept the license on its Hugging Face page, then
hf auth login

python -m air.data                         # downloads FiQA, prints dataset statistics
python -m air.retrieve --model bm25 --split dev
python -m air.retrieve --model minilm --split dev
python -m air.retrieve --model gemma --split dev
python -m air.hybrid --dense minilm --split dev --live
python -m air.hybrid --dense gemma --split dev --live
python -m air.evaluate --split dev --runs bm25 minilm hybrid-minilm gemma hybrid-gemma
python -m air.plots --split dev

# Fine-tuning and checkpoint comparison
python -m air.finetune                     # trains on train, selects on dev
python -m air.retrieve --model minilm-ft --split dev
python -m air.hybrid --dense minilm-ft --split dev --live
python -m air.evaluate --split dev --runs bm25 minilm hybrid-minilm minilm-ft hybrid-minilm-ft gemma hybrid-gemma
python -m air.plots --split dev
python -m air.latency                      # latency of all models in one session

# Final results on test (after all settings are fixed)
for m in bm25 minilm minilm-ft gemma; do python -m air.retrieve --model $m --split test; done
for m in minilm minilm-ft gemma; do python -m air.hybrid --dense $m --split test --live; done
python -m air.evaluate --split test --runs bm25 minilm hybrid-minilm minilm-ft hybrid-minilm-ft gemma hybrid-gemma
python -m air.plots --split test
```

Tested on:

- *dev* runs of BM25, MiniLM, EmbeddingGemma and their hybrids: Python 3.12.8, macOS 26.7.3 (Apple Silicon, 24 GB)
- fine-tuning, all runs of the fine-tuned model, all *test* runs and the latency comparison: Python 3.12.10, macOS 26.5.1 (Apple M2 Pro, 32 GB)

## Dataset

FiQA-2018 from the BEIR benchmark: 57,638 financial forum answers (corpus), 6,648 questions
(train 5,500 / dev 500 / test 648) and 17,110 relevance judgments. Loaded automatically from
Hugging Face: [BeIR/fiqa](https://huggingface.co/datasets/BeIR/fiqa) and
[BeIR/fiqa-qrels](https://huggingface.co/datasets/BeIR/fiqa-qrels).

## External code, models and data

- FiQA-2018 / BEIR — Thakur et al., *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models*, NeurIPS Datasets & Benchmarks 2021. License: CC BY-SA 4.0 according to the Hugging Face pages of [the dataset](https://huggingface.co/datasets/BeIR/fiqa) and [the relevance judgments](https://huggingface.co/datasets/BeIR/fiqa-qrels).
- [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (Apache 2.0)
- [EmbeddingGemma-300M](https://huggingface.co/google/embeddinggemma-300m) (Gemma Terms of Use)
- [sentence-transformers](https://github.com/UKPLab/sentence-transformers), [bm25s](https://github.com/xhluca/bm25s), [ranx](https://github.com/AmenRa/ranx)
- Cormack, Clarke & Büttcher, *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods*, SIGIR 2009.

## Generative AI statement

Generative AI tools (Claude and ChatGPT/Codex) were used to assist with project setup, implementation, debugging, evaluation and documentation.
All AI-assisted contributions were reviewed by the group, which takes full responsibility for the submitted work.
