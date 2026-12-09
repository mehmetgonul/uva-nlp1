"""Hyperparameter search for the ConceptNet LSTM on SNLI."""

# Cross-validation settings from Project 1
SEEDS = [42]
NUM_FOLDS = 5

# Embedding initialization and LSTM encoder
EMBEDDING_MODELS = ["finetuned"]
LSTM_HIDDEN_SIZES = [40]
LSTM_NUM_LAYERS = [4]
LSTM_BIDIRECTIONAL = [False]

# Each tuple gives the classifier's hidden layer widths in order.
CLASSIFIER_HIDDEN_SIZES = [(50, 50)]
CLASSIFIER_DROPOUT_RATES = [0.1]

LEARNING_RATES = [1e-3]
WEIGHT_DECAYS = [1e-4]
BATCH_SIZES = [256]
NUM_EPOCHS = [20]
PAIR_REPEATS = 2


def lstm_run_stem(depth, hidden_size, bidirectional, embedding_model):
    direction_suffix = "-bidir" if bidirectional else ""
    stem = f"lstm{depth}x{hidden_size}{direction_suffix}"
    if embedding_model == "frozen":
        return f"frozen-{stem}"  # backward compatability
    if embedding_model in ("finetuned", "scratch"):
        return f"{stem}-{embedding_model}"
    raise ValueError(f"Unknown embedding model: {embedding_model}")


if __name__ == "__main__":
    import argparse
    import sys
    from itertools import product
    from pathlib import Path

    import torch

    rnn_dir = Path(__file__).resolve().parent
    project_dir = rnn_dir.parents[2]
    sys.path[:0] = [str(rnn_dir.parent), str(project_dir)]
    from rnn import data, experiment

    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=rnn_dir / "output" / "conceptnet")
    parser.add_argument("--device", default=device)
    parser.add_argument("--fold", type=int, choices=range(NUM_FOLDS), action="append",
                        help="Train this fold. Repeat the flag to select multiple folds.")
    args = parser.parse_args()
    output_dir = args.output_dir
    device = args.device
    corpus = None

    for seed in SEEDS:
        folds = None
        grid = product(
            EMBEDDING_MODELS, LSTM_HIDDEN_SIZES, LSTM_NUM_LAYERS, LSTM_BIDIRECTIONAL,
            CLASSIFIER_HIDDEN_SIZES, CLASSIFIER_DROPOUT_RATES,
            LEARNING_RATES, WEIGHT_DECAYS, BATCH_SIZES, NUM_EPOCHS,
        )
        for (
            embedding_model, hidden_size, depth, bidirectional, widths, dropout,
            lr, weight_decay, batch_size, epochs,
        ) in grid:
            head = "-".join(map(str, widths)) or "linear"
            stem = lstm_run_stem(depth, hidden_size, bidirectional, embedding_model)
            name = (
                f"{stem}-mlp{head}-drop{dropout}"
                f"-lr{lr}-wd{weight_decay}-batch{batch_size}-epochs{epochs}-cv{NUM_FOLDS}"
                f"-pairx{PAIR_REPEATS}"
            )
            run_dir = output_dir / name / f"seed-{seed}"
            requested_folds = range(NUM_FOLDS) if args.fold is None else dict.fromkeys(args.fold)
            pending_folds = [
                fold for fold in requested_folds
                if not all((run_dir / f"fold-{fold}" / artifact).is_file()
                           for artifact in ("model.json", "model.pt", "metric.json", "predictions.csv.gz"))
            ]
            if not pending_folds:
                print(f"Skipping completed folds: {run_dir}", flush=True)
                continue

            if corpus is None:
                corpus, embeddings, row_ids = data.load_snli_training(
                    project_dir / "cache", pair_repeats=PAIR_REPEATS,
                )
                table_path = data.save_numberbatch(embeddings, output_dir)
                print(f"Data ready | {len(corpus):,} SNLI pairs | device={device}", flush=True)
            if folds is None:
                folds = data.cross_validation_split(corpus, row_ids, NUM_FOLDS, seed)

            print(f"Running {name}, seed={seed}, folds={pending_folds}", flush=True)
            run = experiment.cross_validation(
                data_splits=folds,
                outcome_space=data.SNLI_LABELS,
                tokenizer=None,  # The corpus already contains token IDs.
                emb_model=embeddings,
                enc_type="lstm",
                enc_kwargs={
                    "hidden_size": hidden_size,
                    "num_layers": depth,
                    "bidirectional": bidirectional,
                    "freeze_embeddings": embedding_model == "frozen",
                },
                regressor_kwargs={"hidden_sizes": widths, "dropout": dropout},
                opt_kwargs={
                    "learning_rate": lr,
                    "weight_decay": weight_decay,
                    "batch_size": batch_size,
                    "num_epochs": epochs,
                },
                device=device,
                seed=seed,
                shared_table=table_path,
                random_init_embeddings=embedding_model == "scratch",
                pair_repeats=PAIR_REPEATS,
                folds=pending_folds,
                save_to=run_dir,
            )
            print(f"Validation accuracies: {run['accuracies']}", flush=True)
