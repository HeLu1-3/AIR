"""Retrieve the top-100 documents for every query of a split and record latency.

Usage (from the repo root):
    python -m air.retrieve --model bm25
    python -m air.retrieve --model minilm
    python -m air.retrieve --model gemma
    python -m air.retrieve --model minilm-ft      # after python -m air.finetune

Writes runs/<model>_<split>.trec and results/latency_<model>_<split>.json.
"""

import argparse
import json
import time

import numpy as np
from ranx import Run
from tqdm import tqdm

from air.config import DENSE_MODELS, RESULTS_DIR, RUNS_DIR, TOP_K
from air.data import load_corpus, load_split
from air.retrievers import BM25Retriever, DenseRetriever, HybridRetriever


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=["bm25", *DENSE_MODELS])
    p.add_argument("--split", default="test", choices=["dev", "test"])
    args = p.parse_args()

    retrieve(args.model, args.split)


def retrieve(model: str, split: str, *, hybrid: bool = False):
    corpus = load_corpus()
    queries, _ = load_split(split)

    t0 = time.perf_counter()
    if model == "bm25":
        retriever = BM25Retriever(corpus)
    else:
        batch_size = 8 if model == "gemma" else 64
        retriever = DenseRetriever(DENSE_MODELS[model], corpus, cache_name=model, batch_size=batch_size)
        if hybrid:
            retriever = HybridRetriever(BM25Retriever(corpus), retriever)
            model = f"hybrid-{model}"
    index_time = time.perf_counter() - t0

    # Warm-up so model loading / first-call overhead doesn't count as latency.
    retriever.search(next(iter(queries.values())), TOP_K)

    run, latencies = {}, []
    for qid, text in tqdm(queries.items(), desc=f"{model} [{split}]"):
        t = time.perf_counter()
        run[qid] = retriever.search(text, TOP_K)
        latencies.append((time.perf_counter() - t) * 1000)

    name = f"{model}_{split}"
    Run(run, name=model).save(str(RUNS_DIR / f"{name}.trec"))
    lat = np.array(latencies)
    stats = {
        "model": model, "split": split, "n_queries": len(lat),
        "index_or_encode_seconds": round(index_time, 2),
        "latency_ms_mean": round(float(lat.mean()), 3),
        "latency_ms_median": round(float(np.median(lat)), 3),
        "latency_ms_p95": round(float(np.percentile(lat, 95)), 3),
    }
    (RESULTS_DIR / f"latency_{name}.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
