"""Plot training curves (mAP and losses) of several runs on the same axes.

Each run directory must contain the results.csv written by ultralytics.

Example (the paper's Fig. 11, from the logs shipped in results/):
    python tools/plot_curves.py results/ablation/yolov8n results/ablation/yolov8n-CCA-AIFI-CARAFE \
        --labels YOLOv8n Ours --out results/figures/curves.png
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

PANELS = [
    ("metrics/mAP50(B)", "mAP@0.5"),
    ("metrics/mAP50-95(B)", "mAP@0.5:0.95"),
    ("metrics/precision(B)", "Precision"),
    ("metrics/recall(B)", "Recall"),
    ("train/box_loss", "train box loss"),
    ("train/cls_loss", "train cls loss"),
    ("val/box_loss", "val box loss"),
    ("val/cls_loss", "val cls loss"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="folders containing results.csv")
    ap.add_argument("--labels", nargs="*")
    ap.add_argument("--out", default="curves.png")
    args = ap.parse_args()
    labels = args.labels or [Path(r).name for r in args.runs]

    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    for run, label in zip(args.runs, labels):
        df = pd.read_csv(Path(run) / "results.csv")
        df.columns = df.columns.str.strip()  # ultralytics pads column names with spaces
        for ax, (col, title) in zip(axes.flat, PANELS):
            ax.plot(df["epoch"], df[col], label=label, linewidth=1.2)
            ax.set_title(title)
            ax.set_xlabel("epoch")
    for ax in axes.flat:
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
