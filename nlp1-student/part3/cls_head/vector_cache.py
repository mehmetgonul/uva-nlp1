import fcntl
import hashlib
import json
import pickle
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from .data_nli import cross_validation_split

DEFAULT_CACHE_ROOT = Path(__file__).resolve().parent / "cache"
CACHE_VERSION = 2


def _json_bytes(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":")).encode("utf-8")


def _atomic_save(value, path, *, as_json=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=".pending-", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        if as_json:
            temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
        else:
            # A file object also works on older PyTorch versions whose zip
            # writer rejects temporary filenames beginning with a dot.
            with temporary.open("wb") as stream:
                torch.save(value, stream)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _load_payload(path, identity, labels=None, row_ids=None):
    if not path.is_file():
        return None
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        metadata = payload["metadata"]
        features = payload["features"]
        cached_labels = payload["labels"]
        cached_row_ids = payload["row_ids"]
        if metadata["identity"] != identity:
            return None
        if features.ndim != 2 or features.shape != (len(cached_labels), metadata["hidden_size"]):
            return None
        if str(features.dtype) != identity["representation"]["dtype"]:
            return None
        if cached_labels.dtype != torch.long or cached_row_ids.dtype != torch.long:
            return None
        if cached_row_ids.shape != cached_labels.shape:
            return None
        if labels is not None and not torch.equal(cached_labels, labels):
            return None
        if row_ids is not None and not torch.equal(cached_row_ids, row_ids):
            return None
        for chunk in features.split(4096):
            if not torch.isfinite(chunk).all().item():
                return None
        return payload
    except (OSError, EOFError, RuntimeError, ValueError, TypeError, KeyError,
            AttributeError, pickle.UnpicklingError):
        return None


def _save_indices_if_needed(indices, path):
    try:
        existing = torch.load(path, map_location="cpu", weights_only=True)
        if torch.equal(existing, indices):
            return
    except (OSError, EOFError, RuntimeError, ValueError, TypeError, pickle.UnpicklingError):
        pass
    _atomic_save(indices, path)


def _prepare_fold_indices(cache_dir, size, k, seed):
    splits = cross_validation_split(range(size), k=k, seed=seed)
    folds = {}
    for fold, split in splits.items():
        directory = cache_dir / "splits" / f"k-{k}" / f"seed-{seed}" / f"fold-{fold}"
        training_ids = torch.tensor(split["training_ids"], dtype=torch.long)
        validation_ids = torch.tensor(split["validation_ids"].tolist(), dtype=torch.long)
        _save_indices_if_needed(training_ids, directory / "train_ids.pt")
        _save_indices_if_needed(validation_ids, directory / "validation_ids.pt")
        folds[fold] = {"training_ids": training_ids, "validation_ids": validation_ids}
    return folds


def load_or_create_vector_cache(pairs, row_ids, representation, build_vectors, *,
                                cache_root=None, k=5, seed=42):
    """Reuse a complete matching cache, or atomically build it under a lock.

    ``pairs`` and ``row_ids`` must retain the filtered dataset's original order.
    Fold indices address rows of the shared tensor; stored row_ids retain the
    original SNLI IDs for comparisons. Each seed has its own vector identity;
    folds with the same seed share one matrix, independent of k.
    The builder returns the CPU feature matrix.
    """
    if not pairs or len(pairs) != len(row_ids):
        raise ValueError("Expected non-empty pairs and one row ID per pair")
    if not 2 <= k <= len(pairs):
        raise ValueError("The number of folds must be between 2 and the number of pairs")
    labels = torch.tensor([int(label) for _, _, label in pairs], dtype=torch.long)
    original_ids = torch.tensor(row_ids, dtype=torch.long)

    digest = hashlib.sha256()
    for row_id, pair in zip(original_ids.tolist(), pairs, strict=True):
        premise, hypothesis, label = pair
        digest.update(_json_bytes([row_id, premise, hypothesis, int(label)]))
        digest.update(b"\n")
    identity = {"version": CACHE_VERSION, "seed": seed,
                "dataset_sha256": digest.hexdigest(),
                "representation": representation}
    cache_key = hashlib.sha256(_json_bytes(identity)).hexdigest()
    model_name = representation["model_name"]
    root = DEFAULT_CACHE_ROOT if cache_root is None else Path(cache_root)
    cache_dir = root / model_name / f"seed-{seed}" / cache_key
    cache_dir.mkdir(parents=True, exist_ok=True)

    # A second fold job waits here, then rechecks the completed cache rather
    # than independently repeating the expensive Qwen extraction.
    with (cache_dir / ".lock").open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        payload = _load_payload(cache_dir / "vectors.pt", identity, labels, original_ids)
        cache_hit = payload is not None
        if not cache_hit:
            features = build_vectors().detach().cpu().contiguous()
            for chunk in features.split(4096):
                if not torch.isfinite(chunk).all().item():
                    raise ValueError("Refusing to cache non-finite vectors")
            metadata = {"identity": identity, "num_examples": len(pairs),
                        "hidden_size": features.shape[1], "dtype": str(features.dtype)}
            payload = {"features": features, "labels": labels, "row_ids": original_ids,
                       "metadata": metadata}
            _atomic_save(payload, cache_dir / "vectors.pt")
            
            
        try:
            sidecar = json.loads((cache_dir / "metadata.json").read_text())
        except (OSError, ValueError):
            sidecar = None
        if sidecar != payload["metadata"]:
            _atomic_save(payload["metadata"], cache_dir / "metadata.json", as_json=True)
        folds = _prepare_fold_indices(cache_dir, len(pairs), k, seed)

    return {**payload, "cache_dir": cache_dir, "cache_hit": cache_hit, "folds": folds}
