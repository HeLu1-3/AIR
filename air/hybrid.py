"""
RQ3: fuse BM25 with the best dense model using Reciprocal Rank Fusion (Cormack et al., 2009).

Usage:
    python -m air.hybrid --dense minilm-ft      # pick the RQ2 winner
    python -m air.hybrid --dense minilm-ft --live  # run both searches and measure latency
RRF needs no training (k = 60 as in the original paper), so no dev tuning is required.
"""

import argparse

from ranx import Run

from air.config import DENSE_MODELS, RUNS_DIR, TOP_K
from air.retrievers import reciprocal_rank_fusion


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dense", required=True, choices=DENSE_MODELS)
    p.add_argument("--split", default="test", choices=["dev", "test"])
    p.add_argument("--live", action="store_true", help="run both retrievers and measure end-to-end latency")
    args = p.parse_args()

    if args.live:
        from air.retrieve import retrieve

        retrieve(args.dense, args.split, hybrid=True)
        return

    bm25 = Run.from_file(str(RUNS_DIR / f"bm25_{args.split}.trec")).to_dict()
    dense = Run.from_file(str(RUNS_DIR / f"{args.dense}_{args.split}.trec")).to_dict()
    if bm25.keys() != dense.keys():
        raise ValueError("BM25 and dense runs must cover the same queries")

    scores = {qid: reciprocal_rank_fusion(bm25[qid], dense[qid], TOP_K) for qid in bm25}
    hybrid = Run(scores, name=f"hybrid-{args.dense}")
    out = RUNS_DIR / f"hybrid-{args.dense}_{args.split}.trec"
    hybrid.save(str(out))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
