from copy import deepcopy
from pathlib import Path

import torch
from torch import nn

from .vector_cache import _atomic_save

LABEL_MAPPING = {0: "entailment", 1: "neutral", 2: "contradiction"}


def default_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class ClassificationHead(nn.Module):
    def __init__(self, input_size, hidden_size=256, dropout=0.1):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, len(LABEL_MAPPING)),
        )

    def forward(self, vectors):
        return self.layers(vectors)


def _metrics(labels, predictions, loss):
    confusion = torch.bincount(labels * 3 + predictions, minlength=9).reshape(3, 3).double()
    true_positive = confusion.diag()
    denominator = confusion.sum(0) + confusion.sum(1)
    f1 = torch.where(denominator > 0, 2 * true_positive / denominator, 0)
    return {"loss": float(loss),
            "accuracy": float((labels == predictions).double().mean()),
            "macro_f1": float(f1.mean())}


@torch.no_grad()
def predict_vectors(head, features, *, device="cpu", batch_size=512,
                    labels=None, indices=None):
    """Predict CPU vectors in FP32 batches, optionally selecting cached rows.

    When indices are supplied, labels must still align with the complete feature
    matrix. The returned predictions are in the order of the selected indices.
    """
    if indices is None:
        indices = torch.arange(len(features))
    else:
        indices = torch.as_tensor(indices, dtype=torch.long)
    head.to(device).eval()
    probabilities = torch.empty((len(indices), len(LABEL_MAPPING)), dtype=torch.float32)
    loss_sum = 0.0
    for start in range(0, len(indices), batch_size):
        rows = indices[start:start + batch_size]
        vectors = features[rows].to(device=device, dtype=torch.float32)
        logits = head(vectors)
        batch_probabilities = logits.softmax(dim=-1)
        if labels is not None:
            loss = nn.functional.cross_entropy(logits, labels[rows].to(device), reduction="sum")
            if not torch.isfinite(loss).item():
                raise ValueError("Non-finite classifier validation loss")
        if not torch.isfinite(batch_probabilities).all().item():
            raise ValueError("Non-finite classifier probabilities")
        probabilities[start:start + len(rows)] = batch_probabilities.cpu()
        if labels is not None:
            loss_sum += float(loss.item())
    predictions = probabilities.argmax(dim=-1)
    metrics = {"loss": None, "accuracy": None, "macro_f1": None}
    if labels is not None:
        metrics = _metrics(labels[indices], predictions, loss_sum / len(indices))
    return {"probabilities": probabilities, "predicted_labels": predictions,
            **metrics}


def load_head(checkpoint_path, device="cpu"):
    """Load only the trained MLP; loading the language model is unnecessary."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or checkpoint.get("format_version") != 1:
        raise ValueError("Unsupported classifier checkpoint")
    if checkpoint.get("label_mapping") != LABEL_MAPPING:
        raise ValueError("Classifier checkpoint has an incompatible label mapping")
    config = checkpoint["config"]
    head = ClassificationHead(config["input_size"], config["hidden_size"], config["dropout"])
    head.load_state_dict(checkpoint["state_dict"], strict=True)
    head.to(device).eval()
    return head, checkpoint


def train_fold(cache, fold, *, output_dir, device="cpu", hidden_size=256, dropout=0.1,
               learning_rate=1e-3, weight_decay=1e-4, num_train_epochs=10,
               batch_size=256, eval_batch_size=512):
    """Train all epochs on the other folds; keep the lowest validation loss."""
    features, labels, row_ids = cache["features"], cache["labels"], cache["row_ids"]
    identity = cache["metadata"]["identity"]
    seed = int(identity["seed"])
    head_seed = (seed + int(fold)) % (2 ** 32)
    train_ids = cache["folds"][fold]["training_ids"]
    validation_ids = cache["folds"][fold]["validation_ids"]
    if set(train_ids.tolist()) & set(validation_ids.tolist()):
        raise ValueError("Training and validation rows overlap")
    generator = torch.Generator().manual_seed(head_seed)

    # Reset initialization and dropout for every fold; data shuffling has its own RNG.
    torch.manual_seed(head_seed)
    head = ClassificationHead(features.shape[1], hidden_size, dropout).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=learning_rate, weight_decay=weight_decay)
    config = {"input_size": features.shape[1], "hidden_size": hidden_size, "dropout": dropout,
              "learning_rate": learning_rate, "weight_decay": weight_decay,
              "num_train_epochs": num_train_epochs, "batch_size": batch_size,
              "eval_batch_size": eval_batch_size, "device": str(next(head.parameters()).device),
              "early_stopping": False,
              "head_seed": head_seed, "parameter_dtype": "torch.float32"}
    model_name = identity["representation"]["model_name"]
    directory = Path(output_dir) / model_name / f"seed-{seed}" / f"fold-{fold}"
    checkpoint_path = directory / "classifier.pt"
    history = []
    best_loss, best_epoch, best_state = float("inf"), 0, None
    evaluation = None
    stop_reason = "max_epochs"
    for epoch in range(1, num_train_epochs + 1):
        head.train()
        order = train_ids[torch.randperm(len(train_ids), generator=generator)]
        epoch_loss = 0.0
        for start in range(0, len(order), batch_size):
            rows = order[start:start + batch_size]
            vectors = features[rows].to(device=device, dtype=torch.float32)
            targets = labels[rows].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = head(vectors)
            loss = nn.functional.cross_entropy(logits, targets)
            loss.backward()
            if not torch.isfinite(loss).item():
                raise ValueError("Non-finite classifier training loss")
            optimizer.step()
            epoch_loss += float(loss.item()) * len(rows)
        validation = predict_vectors(head, features, device=device, batch_size=eval_batch_size,
                                     labels=labels, indices=validation_ids)
        history.append({"epoch": epoch, "training_loss": epoch_loss / len(train_ids),
                        "validation_loss": validation["loss"],
                        "validation_accuracy": validation["accuracy"],
                        "validation_macro_f1": validation["macro_f1"]})
        print(f"fold={fold} epoch={epoch} train_loss={history[-1]['training_loss']:.4f} "
              f"val_loss={validation['loss']:.4f} val_accuracy={validation['accuracy']:.4f}")
        # Keep the lowest-loss epoch's weights, metrics and predictions; later ties win.
        if validation["loss"] <= best_loss:
            best_loss, best_epoch = validation["loss"], epoch
            best_state = {name: parameter.detach().cpu().clone()
                          for name, parameter in head.state_dict().items()}
            evaluation = validation

    metrics = {name: evaluation[name] for name in ("loss", "accuracy", "macro_f1")}
    checkpoint = {"format_version": 1, "config": config, "state_dict": best_state,
                  "label_mapping": LABEL_MAPPING, "seed": seed, "fold": fold,
                  "k": len(cache["folds"]), "representation": deepcopy(identity["representation"]),
                  "cache_identity": deepcopy(identity), "cache_dir": str(Path(cache["cache_dir"]).resolve()),
                  "train_ids": train_ids,
                  "validation_ids": validation_ids, "validation_row_ids": row_ids[validation_ids],
                  "best_epoch": best_epoch, "epochs_completed": len(history), "stop_reason": stop_reason,
                  "metrics": metrics}
    _atomic_save(checkpoint, checkpoint_path)
    summary = {"checkpoint_path": str(checkpoint_path), "seed": seed, "fold": fold,
               "k": len(cache["folds"]), "head_seed": head_seed,
               "num_train": len(train_ids),
               "num_validation": len(validation_ids), "best_epoch": best_epoch,
               "epochs_completed": len(history), "stop_reason": stop_reason, "config": config, "metrics": metrics,
               "history": history, "cache_dir": str(cache["cache_dir"])}
    _atomic_save(summary, directory / "metrics.json", as_json=True)
    rows = [{"row_id": int(row_ids[row]), "label": int(labels[row]),
             "predicted_label": int(prediction), "probabilities": probability.tolist()}
            for row, prediction, probability in zip(validation_ids,
                evaluation["predicted_labels"], evaluation["probabilities"], strict=True)]
    _atomic_save({"checkpoint": str(checkpoint_path), "seed": seed, "fold": fold,
                  "metrics": metrics, "predictions": rows},
                 directory / "validation_predictions.json", as_json=True)
    return summary
