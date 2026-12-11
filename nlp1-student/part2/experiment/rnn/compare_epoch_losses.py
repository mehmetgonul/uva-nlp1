"""Summarize available SNLI folds for the two pair-repeat LSTM widths."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def summary(current, baseline):
    records = []
    for path in sorted(baseline.glob("*/seed-42/fold-*/metric.json")):
        report = json.loads(path.read_text())
        for row in report["history"]:
            records.append((40, report["fold"], row["epoch"], row["train_loss"], row["val_loss"]))
    for path in sorted(current.glob("fold-*/loss_history.csv")):
        for row in csv.DictReader(path.open()):
            records.append((80, int(row["fold"]), int(row["epoch"]), float(row["train_loss"]),
                            float(row["validation_loss"])))
    path = current / "loss_history.csv"
    with path.with_suffix(".tmp").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["hidden_size", "fold", "epoch", "train_loss", "validation_loss"])
        writer.writerows(records)
    path.with_suffix(".tmp").replace(path)

    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(10, 4))
    for width, ax in zip((40, 80), axes):
        complete = []
        for epoch in range(1, 21):
            rows = [r for r in records if r[0] == width and r[2] == epoch]
            if len({r[1] for r in rows}) == 5:
                complete.append(rows)
        for col, color, label in ((3, "#236a92", "Training"), (4, "#ac4e18", "Validation")):
            values = [[r[col] for r in rows] for rows in complete]
            x = [rows[0][2] for rows in complete]
            ax.plot(x, list(map(mean, values)), color=color, label=label)
            ax.fill_between(x, list(map(min, values)), list(map(max, values)), color=color, alpha=.16)
        ax.set(title=f"Hidden size {width}", xlabel="Epoch", xlim=(1, 20))
    axes[0].set_ylabel("Negative log-likelihood")
    axes[0].legend()
    fig.suptitle("SNLI training and validation loss · five-fold mean and range")
    fig.tight_layout()
    fig.savefig(current/"width-comparison.tmp", format="png", dpi=160)
    plt.close(fig)
    (current/"width-comparison.tmp").replace(current/"width-comparison.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("current", type=Path)
    parser.add_argument("baseline", type=Path)
    args = parser.parse_args()
    summary(args.current, args.baseline)
