"""Train the width-80 pair×2 LSTM and evaluate every epoch on aligned NLI rows."""
import argparse
import csv
import gzip
import json
import os
import subprocess
import sys
import time
from itertools import chain
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from . import data, experiment
from .rnn_eval import make_loader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "cache", "table", "multinli", "reference", "paraphrases"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--fold", required=True, type=int, choices=range(5))
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--plot-python", default=sys.executable)
    args = parser.parse_args()
    fold = args.fold
    folder = args.work / f"fold-{fold}"
    folder.mkdir(parents=True, exist_ok=True)
    corpus, embeddings, row_ids = data.load_snli_training(args.cache, pair_repeats=2)
    split = data.cross_validation_split(corpus, row_ids, 5, 42)[fold]
    held = split["snli_rows"]
    para = [json.loads(line) for line in args.paraphrases.read_text().splitlines()]
    pos = {k: i for i, k in enumerate(held)}
    indices = [pos[r["row_id"]] for r in para]
    assert len(set(indices)) == len(indices) == 21974
    reference = json.loads(args.reference.read_text())["folds"]
    partition = {key: k for k, keys in enumerate(reference) for key in keys}
    mnli = pq.read_table(args.multinli).to_pylist()
    ids = [f"{i}:{row['pairID']}" for i, row in enumerate(mnli)]
    assert set(ids) == set(partition) and len(ids) == 9832
    loaders = {}
    for fmt, suffix in (("text", ""), ("trees", "_parse")):
        rows = [dict(premise=r["premise"+suffix], hypothesis=r["hypothesis"+suffix], label=r["label"]) for r in mnli]
        loaders["MultiNLI", fmt] = (make_loader(rows, args.table, pair_repeats=2), ids, [partition[i] for i in ids])
    loaders["SNLI paraphrase", "paraphrased"] = (
        make_loader(para, args.table, pair_repeats=2), [r["row_id"] for r in para], [fold]*len(para))
    history = []

    def record(epoch, model, config, train, val):
        destination = folder / f"epoch-{epoch:02d}"
        stage = folder / f".epoch-{epoch:02d}"
        stage.mkdir(exist_ok=True)
        config = dict(config, embedding_table=str(args.table.resolve()))
        (stage/"model.json").write_text(json.dumps(config))
        torch.save(model.state_dict(), stage/"model.pt")
        restored = experiment.load(stage/"model", device="cuda")
        assert all(torch.equal(value, restored.state_dict()[key]) for key, value in model.state_dict().items())
        groups = {}
        gold = np.array(list(chain.from_iterable(val["labels"])))
        pred = np.array(list(chain.from_iterable(val["predictions"])))
        assert np.array_equal(gold[indices], [r["label"] for r in para])
        with gzip.open(stage/"predictions.csv.gz", "wt", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["dataset","format","head_fold","eval_fold","epoch","row_id","label","prediction"])

            def save(dataset, fmt, keys, parts, labels, preds):
                writer.writerows((dataset, fmt, fold, k, epoch, key, y, p)
                                 for key,k,y,p in zip(keys,parts,labels,preds,strict=True))
                for k in set(parts):
                    mask = np.asarray(parts) == k
                    matrix = np.bincount(3*labels[mask]+preds[mask], minlength=9).reshape(3,3)
                    groups[dataset,fmt,k] = matrix

            save("SNLI","text",held,[fold]*len(held),gold,pred)
            save("SNLI paraphrase","original",held[indices],[fold]*len(para),gold[indices],pred[indices])
            for (ds,fmt),(loader,keys,parts) in loaders.items():
                scores = experiment.evaluate(restored,loader,torch.nn.NLLLoss(),"cuda")
                save(ds,fmt,keys,parts,np.array(list(chain.from_iterable(scores["labels"]))),
                     np.array(list(chain.from_iterable(scores["predictions"]))))
        with (stage/"metrics.csv").open("w",newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["dataset","format","fold","eval_fold","epoch","label","n","accuracy","macro_f1",
                             "support","hits","misses","precision","recall"])
            for (ds,fmt,k),m in groups.items():
                hits = m.diagonal()
                support, counts = m.sum(1), m.sum(0)
                for i,label in enumerate(data.SNLI_LABELS):
                    writer.writerow([ds,fmt,fold,k,epoch,label,m.sum(),hits.sum()/m.sum(),
                                     (2*hits/(support+counts).clip(1)).mean(),support[i],hits[i],
                                     support[i]-hits[i],hits[i]/max(1,counts[i]),hits[i]/max(1,support[i])])
        history.append([80,fold,epoch,train["loss"],val["loss"]])
        tmp = folder/"loss_history.tmp"
        with tmp.open("w",newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["hidden_size","fold","epoch","train_loss","validation_loss"])
            writer.writerows(history)
        tmp.replace(folder/"loss_history.csv")
        subprocess.run([args.plot_python, str(Path(__file__).with_name("loss_plot.py")), str(folder)],
                       env={k:v for k,v in os.environ.items() if k != "PYTHONPATH"}, check=True)
        stage.rename(destination)
        print(f"Committed {destination}, train loss {train['loss']:.4f}, validation loss {val['loss']:.4f}",flush=True)
        if args.pilot and epoch == 2:
            while not (folder/"continue").exists():
                time.sleep(10)

    experiment.train(split["training"],split["validation"],None,embeddings,3,"lstm",
                     save_to=folder/"best", enc_kwargs=dict(hidden_size=80,num_layers=4,bidirectional=False,
                     freeze_embeddings=False),regressor_kwargs=dict(hidden_sizes=(50,50),dropout=.1),
                     opt_kwargs=dict(learning_rate=.001,weight_decay=.0001,batch_size=256,num_epochs=20),
                     device="cuda",seed=42,shared_table=args.table.resolve(),pair_repeats=2,epoch_callback=record)


if __name__ == "__main__":
    main()
