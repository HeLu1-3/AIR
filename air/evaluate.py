"""
Score all runs and test whether differences are significant (per-query, paired).

Usage:
    python -m air.evaluate                       # all runs in runs/ for the test split
    python -m air.evaluate --runs bm25 minilm    # only selected models

Writes results/metrics_<split>.json and results/comparison_<split>.md.
The paired Student's t-test over per-query scores is ranx's default; swap
--stat-test fisher for a randomization test.
"""

import argparse
import json

from ranx import Qrels, Run, compare, evaluate

from air.config import METRICS, RESULTS_DIR, RUNS_DIR
from air.data import load_qrels


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="test", choices=["dev", "test"])
    p.add_argument("--runs", nargs="*", help="model short names; default: every run of this split")
    p.add_argument("--stat-test", default="student", choices=["student", "fisher", "tukey"])
    args = p.parse_args()

    qrels = Qrels(load_qrels(args.split))
    names = args.runs or sorted(f.stem.rsplit("_", 1)[0] for f in RUNS_DIR.glob(f"*_{args.split}.trec"))
    runs = [Run.from_file(str(RUNS_DIR / f"{n}_{args.split}.trec"), name=n) for n in names]

    report = compare(qrels=qrels, runs=runs, metrics=METRICS, max_p=0.05, stat_test=args.stat_test)
    print(report)

    (RESULTS_DIR / f"comparison_{args.split}.md").write_text(
        f"Significance: paired {args.stat_test} test, p < 0.05 "
        f"(superscript letters = significantly better than that run)\n\n```\n{report}\n```\n"
    )
    # Plain {model: {metric: score}} table for plotting.
    scores = {r.name: {m: float(v) for m, v in evaluate(qrels, r, METRICS).items()} for r in runs}
    (RESULTS_DIR / f"metrics_{args.split}.json").write_text(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
