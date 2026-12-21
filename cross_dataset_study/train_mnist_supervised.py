"""Train and reload a supervised MNIST CNN without using test labels for selection."""

from __future__ import annotations

import argparse
import csv
import math
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch import Tensor
from torch.nn import functional as F

from structural_learning.train_mnist import load_local_mnist

from .supervised_models import (
    MNISTClassifier,
    load_mnist_checkpoint,
    save_mnist_checkpoint,
)


ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = Path.home() / ".keras" / "datasets" / "mnist.npz"
DEFAULT_CHECKPOINT = ROOT / "checkpoints" / "supervised" / "mnist" / "seed_17.pt"
DEFAULT_RESULTS = ROOT / "results" / "supervised_accuracy.csv"
DEFAULT_SPLIT = ROOT / "splits" / "mnist_seed17.csv"
RESULT_FIELDS = (
    "run_id",
    "timestamp_utc",
    "dataset",
    "architecture",
    "seed",
    "split_seed",
    "train_examples",
    "validation_examples",
    "test_examples",
    "epochs",
    "batch_size",
    "learning_rate",
    "weight_decay",
    "best_epoch",
    "best_validation_accuracy",
    "reloaded_test_accuracy",
    "parameter_count",
    "training_seconds",
    "preprocessing",
    "split_manifest",
    "checkpoint",
)
SPLIT_FIELDS = ("row_index", "label", "split", "seed")


def stratified_mnist_split(
    labels: np.ndarray, validation_count: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    targets = np.asarray(labels)
    if targets.ndim != 1 or targets.size == 0:
        raise ValueError("labels must be a non-empty one-dimensional array")
    if validation_count < np.unique(targets).size:
        raise ValueError("validation_count must include at least one sample per class")
    train_count = targets.size - validation_count
    if train_count < np.unique(targets).size:
        raise ValueError("the training partition must include every class")
    train_indices, validation_indices = train_test_split(
        np.arange(targets.size, dtype=np.int64),
        train_size=train_count,
        test_size=validation_count,
        random_state=seed,
        stratify=targets,
    )
    return train_indices, validation_indices


def save_split_manifest(
    path: Path,
    labels: np.ndarray,
    train_indices: np.ndarray,
    validation_indices: np.ndarray,
    seed: int,
) -> None:
    rows = [
        {
            "row_index": int(index),
            "label": int(labels[index]),
            "split": split,
            "seed": seed,
        }
        for split, indices in (
            ("train", train_indices),
            ("validation", validation_indices),
        )
        for index in indices
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with path.open(newline="", encoding="utf-8") as source:
            existing_rows = list(csv.DictReader(source))
        expected_rows = [
            {name: str(row[name]) for name in SPLIT_FIELDS} for row in rows
        ]
        if existing_rows != expected_rows:
            raise FileExistsError(
                f"MNIST split manifest differs from the requested split: {path}"
            )
        return
    with path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=SPLIT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def evaluate_accuracy(
    model: MNISTClassifier,
    images: Tensor,
    labels: Tensor,
    batch_size: int,
) -> float:
    model.eval()
    correct = 0
    for start in range(0, images.shape[0], batch_size):
        batch = images[start : start + batch_size]
        targets = labels[start : start + batch_size]
        correct += int((model(batch).argmax(dim=1) == targets).sum().item())
    return correct / labels.shape[0]


def append_result(path: Path, row: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size:
        with path.open(newline="", encoding="utf-8") as source:
            fields = tuple(next(csv.reader(source), []))
        if fields != RESULT_FIELDS:
            raise ValueError(f"result CSV has an incompatible header: {path}")
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=RESULT_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def train_mnist(
    *,
    dataset_path: Path = DEFAULT_DATASET,
    checkpoint_path: Path = DEFAULT_CHECKPOINT,
    results_path: Path = DEFAULT_RESULTS,
    split_path: Path = DEFAULT_SPLIT,
    epochs: int = 5,
    batch_size: int = 256,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    validation_count: int = 5000,
    seed: int = 17,
    split_seed: int | None = None,
    threads: int = 4,
    overwrite_checkpoint: bool = False,
) -> dict[str, float | int | str]:
    if epochs < 1 or batch_size < 1 or threads < 1:
        raise ValueError("epochs, batch_size, and threads must be positive")
    if validation_count < 1:
        raise ValueError("validation_count must be positive")
    effective_split_seed = seed if split_seed is None else split_seed
    if effective_split_seed < 0:
        raise ValueError("split_seed must be nonnegative")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be positive and finite")
    if not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("weight_decay must be nonnegative and finite")
    if checkpoint_path.exists() and not overwrite_checkpoint:
        raise FileExistsError(
            f"checkpoint already exists: {checkpoint_path}; pass "
            "--overwrite-checkpoint or choose another path"
        )

    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    train_images, train_labels, test_images, test_labels = load_local_mnist(
        dataset_path.expanduser()
    )
    train_indices, validation_indices = stratified_mnist_split(
        train_labels.numpy(), validation_count, effective_split_seed
    )
    save_split_manifest(
        split_path.expanduser(),
        train_labels.numpy(),
        train_indices,
        validation_indices,
        effective_split_seed,
    )
    train_index_tensor = torch.from_numpy(train_indices)
    validation_index_tensor = torch.from_numpy(validation_indices)
    fit_images = train_images[train_index_tensor]
    fit_labels = train_labels[train_index_tensor]
    validation_images = train_images[validation_index_tensor]
    validation_labels = train_labels[validation_index_tensor]

    model = MNISTClassifier()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    generator = torch.Generator(device="cpu").manual_seed(seed)
    best_validation_accuracy = -1.0
    best_epoch = 0
    training_started = time.monotonic()

    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(fit_images.shape[0], generator=generator)
        loss_sum = 0.0
        processed = 0
        for start in range(0, order.shape[0], batch_size):
            indices = order[start : start + batch_size]
            logits = model(fit_images[indices])
            loss = F.cross_entropy(logits, fit_labels[indices])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            batch_count = indices.numel()
            loss_sum += float(loss.detach()) * batch_count
            processed += batch_count

        validation_accuracy = evaluate_accuracy(
            model, validation_images, validation_labels, batch_size
        )
        mean_loss = loss_sum / processed
        print(
            f"epoch {epoch}/{epochs}: train_loss={mean_loss:.5f}, "
            f"validation_accuracy={validation_accuracy:.4%}"
        )
        if validation_accuracy > best_validation_accuracy:
            best_validation_accuracy = validation_accuracy
            best_epoch = epoch
            save_mnist_checkpoint(
                checkpoint_path,
                model,
                {
                    "dataset": "MNIST",
                    "architecture": MNISTClassifier.ARCHITECTURE,
                    "seed": seed,
                    "split_seed": effective_split_seed,
                    "train_examples": int(fit_images.shape[0]),
                    "validation_examples": int(validation_images.shape[0]),
                    "test_examples": int(test_images.shape[0]),
                    "validation_count": validation_count,
                    "best_epoch": best_epoch,
                    "best_validation_accuracy": best_validation_accuracy,
                    "epochs_requested": epochs,
                    "batch_size": batch_size,
                    "optimizer": "AdamW",
                    "learning_rate": learning_rate,
                    "weight_decay": weight_decay,
                    "preprocessing": "native 28x28 grayscale, float32 in [0,1], no augmentation",
                    "split_manifest": str(split_path.expanduser().resolve()),
                },
            )

    training_seconds = time.monotonic() - training_started
    best_model, metadata = load_mnist_checkpoint(checkpoint_path)
    if int(metadata["seed"]) != seed or int(metadata["best_epoch"]) != best_epoch:
        raise ValueError("reloaded checkpoint metadata does not match the training run")
    reloaded_validation_accuracy = evaluate_accuracy(
        best_model, validation_images, validation_labels, batch_size
    )
    if not math.isclose(
        reloaded_validation_accuracy,
        best_validation_accuracy,
        rel_tol=0,
        abs_tol=1e-12,
    ):
        raise ValueError("reloaded checkpoint validation accuracy changed")
    test_accuracy = evaluate_accuracy(best_model, test_images, test_labels, batch_size)
    result: dict[str, object] = {
        "run_id": uuid.uuid4().hex,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "MNIST",
        "architecture": MNISTClassifier.ARCHITECTURE,
        "seed": seed,
        "split_seed": effective_split_seed,
        "train_examples": int(fit_images.shape[0]),
        "validation_examples": int(validation_images.shape[0]),
        "test_examples": int(test_images.shape[0]),
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "best_epoch": best_epoch,
        "best_validation_accuracy": f"{best_validation_accuracy:.8f}",
        "reloaded_test_accuracy": f"{test_accuracy:.8f}",
        "parameter_count": sum(parameter.numel() for parameter in best_model.parameters()),
        "training_seconds": f"{training_seconds:.2f}",
        "preprocessing": "native 28x28 grayscale, float32 in [0,1], no augmentation",
        "split_manifest": str(split_path.expanduser().resolve()),
        "checkpoint": str(checkpoint_path.expanduser().resolve()),
    }
    append_result(results_path.expanduser(), result)
    print(
        f"reloaded best checkpoint: validation={best_validation_accuracy:.4%}, "
        f"official test={test_accuracy:.4%}, best_epoch={best_epoch}, "
        f"checkpoint={checkpoint_path}"
    )
    return {
        "best_validation_accuracy": best_validation_accuracy,
        "reloaded_test_accuracy": test_accuracy,
        "best_epoch": best_epoch,
        "training_seconds": training_seconds,
        "checkpoint": str(checkpoint_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--results-csv", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--split-manifest", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--validation-count", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--split-seed", type=int, default=None)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--overwrite-checkpoint", action="store_true")
    args = parser.parse_args()
    train_mnist(
        dataset_path=args.dataset,
        checkpoint_path=args.checkpoint,
        results_path=args.results_csv,
        split_path=args.split_manifest,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        validation_count=args.validation_count,
        seed=args.seed,
        split_seed=args.split_seed,
        threads=args.threads,
        overwrite_checkpoint=args.overwrite_checkpoint,
    )


if __name__ == "__main__":
    main()
