"""Shared settings: paths, model names and evaluation constants."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data"          # Hugging Face cache (git-ignored)
CACHE_DIR = ROOT / "cache"        # BM25 index + corpus embeddings (git-ignored)
MODELS_DIR = ROOT / "models"      # fine-tuned checkpoints (git-ignored)
RUNS_DIR = ROOT / "runs"          # top-100 rankings per model (TREC format, committed)
RESULTS_DIR = ROOT / "results"    # metric tables, latency, significance (committed)
PLOTS_DIR = ROOT / "plots"        # generated figures (committed)

# Short names used on the command line -> Hugging Face model ids / local paths
DENSE_MODELS = {
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",
    "minilm-ft": str(MODELS_DIR / "minilm-bs128-lr2e-5"),  # best of the sweep on dev
    "gemma": "google/embeddinggemma-300m",
}

TOP_K = 100                                   # documents retrieved per query
METRICS = ["ndcg@10", "recall@100", "mrr@10"]  # ndcg@10 is the main metric
SEED = 42

for d in (DATA_DIR, CACHE_DIR, MODELS_DIR, RUNS_DIR, RESULTS_DIR, PLOTS_DIR):
    d.mkdir(exist_ok=True)
