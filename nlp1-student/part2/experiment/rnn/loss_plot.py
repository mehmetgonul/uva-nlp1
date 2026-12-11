"""Draw the per-epoch SNLI loss curves of a fold."""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def draw(folder):
    with (folder/"loss_history.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    epochs = [int(r["epoch"]) for r in rows]
    val = [float(r["validation_loss"]) for r in rows]
    best = min(range(len(rows)), key=lambda i:(val[i],-epochs[i]))
    fig, ax = plt.subplots(figsize=(7,4))
    ax.plot(epochs,[float(r["train_loss"]) for r in rows],".-",label="Training")
    ax.plot(epochs,val,".-",label="Validation")
    ax.scatter(epochs[best],val[best],marker="*",s=140,color="black",label="Lowest validation loss")
    ax.set(xlabel="Epoch",ylabel="Negative log-likelihood",title=f"SNLI · LSTM pair×2 · width 80 · fold {rows[0]['fold']}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(folder/"loss.tmp",format="png",dpi=160)
    plt.close(fig)
    (folder/"loss.tmp").replace(folder/"loss.png")


if __name__ == "__main__":
    draw(Path(sys.argv[1]))
