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
  and we reserve *test* for the final comparison.
- **Retrieval:** each model indexes/encodes the full corpus once; every test query retrieves its top 100 documents.
- **Metrics:** nDCG@10 (main), Recall@100, MRR@10, and per-query latency (median, p95; measured on one machine for all models).
- **Fine-tuning:** MultipleNegativesRankingLoss with in-batch negatives, batch size 128, lr 2e-5, 3 epochs, no duplicate texts per batch.
  Batch size (64, 128) and learning rate (2e-5, 5e-5, 1e-4) were chosen by nDCG@10 on *dev*.
- **Fusion:** RRF with k = 60, no training.
- **Seed:** 42.

## Results (dev)

| Model | nDCG@10 | Recall@100 | MRR@10 |
|---|---|---|---|
| BM25 | 0.259 | 0.549 | 0.316 |
| MiniLM | 0.388 | 0.720 | 0.453 |
| BM25 + MiniLM | 0.369 | 0.713 | 0.443 |
| MiniLM fine-tuned | 0.415 | 0.735 | 0.484 |
| BM25 + MiniLM fine-tuned | 0.387 | 0.721 | 0.458 |
| **EmbeddingGemma** | **0.496** | **0.812** | **0.569** |
| BM25 + EmbeddingGemma | 0.390 | 0.776 | 0.470 |

Preliminary findings on the 500 dev queries (paired t-test, p < 0.05):

- **RQ1:** every dense model significantly outperforms BM25 on all three metrics.
- **RQ2:** fine-tuning significantly improves MiniLM in nDCG@10 (0.388 to 0.415) and MRR@10, but not in Recall@100.
  EmbeddingGemma remains significantly better on all three metrics.
- **RQ3:** fusing BM25 with a dense model lowers all three metrics compared with that dense model alone.

The fine-tuned MiniLM was also selected on dev, so its dev scores are slightly optimistic; *test* decides.
Its latency is not in the plot yet because it has to be measured on the same machine as the other models.

![Effectiveness](plots/metrics_dev.png)
![Latency](plots/latency_dev.png)

All plots: [`plots/`](plots/) · full significance report: [`results/comparison_dev.md`](results/comparison_dev.md)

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
```

Validation runs used Python 3.12.8 on macOS 26.7.3 (Apple Silicon, 24 GB).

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

Generative AI tools (Claude and ChatGPT/Codex) were used to assist with project setup, implementation, debugging, evaluation and documentation.
All AI-assisted contributions were reviewed by the group, which takes full responsibility for the submitted work.
