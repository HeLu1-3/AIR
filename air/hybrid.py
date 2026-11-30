"""RQ3: fuse BM25 with the best dense model using Reciprocal Rank Fusion (Cormack et al., 2009).

Usage:
    python -m air.hybrid --dense minilm-ft      # pick the RQ2 winner
RRF needs no training (k = 60 as in the original paper), so no dev tuning is required.
"""

import argparse

from ranx import Run, fuse

from air.config import RUNS_DIR


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dense", required=True, help="short name of the RQ2 winner, e.g. minilm-ft or gemma")
    p.add_argument("--split", default="test", choices=["dev", "test"])
    args = p.parse_args()

    bm25 = Run.from_file(str(RUNS_DIR / f"bm25_{args.split}.trec"), name="bm25")
    dense = Run.from_file(str(RUNS_DIR / f"{args.dense}_{args.split}.trec"), name=args.dense)

    hybrid = fuse(runs=[bm25, dense], method="rrf")
    hybrid.name = f"hybrid-{args.dense}"
    out = RUNS_DIR / f"hybrid-{args.dense}_{args.split}.trec"
    hybrid.save(str(out))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
