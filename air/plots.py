"""Bar charts of effectiveness metrics and median latency per model.

Usage:
    python -m air.plots [--split dev|test]
Reads results/metrics_<split>.json and results/latency_*_<split>.json, writes PNGs to plots/.
"""

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np

from air.config import METRICS, PLOTS_DIR, RESULTS_DIR


def plot_metrics(split: str = "test"):
    data = json.loads((RESULTS_DIR / f"metrics_{split}.json").read_text())
    models = list(data)
    x = np.arange(len(METRICS))
    width = 0.8 / len(models)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, m in enumerate(models):
        vals = [data[m][metric] for metric in METRICS]
        ax.bar(x + i * width - 0.4 + width / 2, vals, width, label=m)
    ax.set_xticks(x, METRICS)
    ax.set_ylabel("score")
    ax.set_ylim(0, 1)
    ax.set_title(f"Retrieval effectiveness on FiQA ({split} split)")
    ax.legend(frameon=False, ncol=min(len(models), 3))
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / f"metrics_{split}.png", dpi=200)


def plot_latency(split: str = "test"):
    files = sorted(RESULTS_DIR.glob(f"latency_*_{split}.json"))
    stats = [json.loads(f.read_text()) for f in files]
    if not stats:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    stats.sort(key=lambda s: s["latency_ms_median"], reverse=True)   # fastest model on top
    bars = ax.barh([s["model"] for s in stats], [s["latency_ms_median"] for s in stats])
    ax.bar_label(bars, fmt="%.1f", padding=3)
    ax.margins(x=0.1)
    ax.set_xlabel("median latency per query (ms)")
    ax.set_title(f"Retrieval latency ({split} split, same machine)")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / f"latency_{split}.png", dpi=200)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    args = parser.parse_args()
    plot_metrics(args.split)
    plot_latency(args.split)
    print(f"plots written to {PLOTS_DIR}")
