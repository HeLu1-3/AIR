"""
Load FiQA-2018 (BEIR) from Hugging Face.

Splits (queries): train 5,500 / dev 500 / test 648. Corpus: 57,638 documents.
Only the train split is used for fine-tuning, dev for model selection and the
test split exactly once for the final numbers (no leakage).
"""

from collections import defaultdict

from datasets import load_dataset

from air.config import DATA_DIR

SPLITS = ("train", "dev", "test")


def load_corpus() -> dict[str, str]:
    """Return {doc_id: text}. FiQA titles are mostly empty, so title + text are joined."""
    ds = load_dataset("BeIR/fiqa", "corpus", split="corpus", cache_dir=DATA_DIR)
    return {str(r["_id"]): f"{r['title']} {r['text']}".strip() for r in ds}


def load_queries() -> dict[str, str]:
    """Return {query_id: text} for all splits; filter by qrels to get one split."""
    ds = load_dataset("BeIR/fiqa", "queries", split="queries", cache_dir=DATA_DIR)
    return {str(r["_id"]): r["text"] for r in ds}


def load_qrels(split: str) -> dict[str, dict[str, int]]:
    """Return {query_id: {doc_id: relevance}} for one split."""
    assert split in SPLITS, f"split must be one of {SPLITS}"
    hf_split = "validation" if split == "dev" else split
    ds = load_dataset("BeIR/fiqa-qrels", split=hf_split, cache_dir=DATA_DIR)
    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    for r in ds:
        if int(r["score"]) > 0:
            qrels[str(r["query-id"])][str(r["corpus-id"])] = int(r["score"])
    return dict(qrels)


def load_split(split: str):
    """Convenience: (queries of this split, qrels of this split)."""
    qrels = load_qrels(split)
    all_queries = load_queries()
    queries = {qid: all_queries[qid] for qid in qrels}
    return queries, qrels


if __name__ == "__main__":
    corpus = load_corpus()
    print(f"corpus: {len(corpus):,} documents")
    for s in SPLITS:
        q, qr = load_split(s)
        n_judg = sum(len(v) for v in qr.values())
        print(f"{s:>5}: {len(q):,} queries, {n_judg:,} relevance judgments")
