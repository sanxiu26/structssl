"""Train a supervised classifier on the structural model's MNIST backbone."""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from structural_learning.train_mnist import load_local_mnist

from .supervised_models import (
    MNISTMatchedBackboneClassifier,
    load_matched_backbone_checkpoint,
    save_matched_backbone_checkpoint,
)
from .train_mnist_matched_structural import load_mnist_split


ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = Path.home() / ".keras" / "datasets" / "mnist.npz"
DEFAULT_SPLIT = ROOT / "splits" / "mnist_seed17.csv"
DEFAULT_CHECKPOINT = (
    ROOT / "checkpoints" / "supervised" / "mnist_matched_backbone" / "seed_17.pt"
)
DEFAULT_RESULTS = ROOT / "results" / "mnist_same_backbone_control.csv"
DEFAULT_REPRESENTATIONS = (
    ROOT / "representations" / "mnist_seed17_matched_backbone.npz"
)
MATCHED_RESULTS = ROOT / "results" / "mnist_matched_comparison.csv"
RESULT_FIELDS = (
    "dataset",
    "architecture",
    "split_seed",
    "training_seed",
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
    "structural_probe_test_accuracy",
    "accuracy_delta_vs_structural_probe_pp",
    "parameter_count",
    "training_seconds",
    "split_manifest",
    "checkpoint",
)


@torch.no_grad()
def evaluate_accuracy(
    model: MNISTMatchedBackboneClassifier,
    images: Tensor,
    labels: Tensor,
    batch_size: int,
) -> float:
    model.eval()
    correct = 0
    for start in range(0, labels.shape[0], batch_size):
        end = start + batch_size
        correct += int(
            (model(images[start:end]).argmax(dim=1) == labels[start:end]).sum()
        )
    return correct / labels.shape[0]


@torch.no_grad()
def save_test_representations(
    model: MNISTMatchedBackboneClassifier,
    images: Tensor,
    labels: Tensor,
    path: Path,
    batch_size: int,
    metadata: dict[str, object],
) -> float:
    model.eval()
    feature_batches = []
    logit_batches = []
    for start in range(0, labels.shape[0], batch_size):
        image_batch = images[start : start + batch_size]
        feature_batches.append(model.forward_features(image_batch).cpu())
        logit_batches.append(model.classifier(feature_batches[-1]).cpu())
    features = torch.cat(feature_batches)
    logits = torch.cat(logit_batches)
    accuracy = float((logits.argmax(dim=1) == labels).float().mean())
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        test_features=features.numpy(),
        test_logits=logits.numpy(),
        test_labels=labels.numpy(),
        metadata=np.asarray(json.dumps(metadata, sort_keys=True)),
    )
    return accuracy


def _read_structural_probe_accuracy(
    path: Path, seed: int, split_seed: int
) -> float:
    with path.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    matches = [
        row
        for row in rows
        if row["dataset"] == "MNIST"
        and int(row["training_seed"]) == seed
        and int(row["split_seed"]) == split_seed
    ]
    if len(matches) != 1:
        raise ValueError(
            f"expected one matched structural result for seed {seed}, found {len(matches)}"
        )
    return float(matches[0]["trained_structural_probe_test_accuracy"])


def _append_result(
    path: Path, row: dict[str, object], *, overwrite: bool = False
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    existing: list[dict[str, str]] = []
    if path.exists() and path.stat().st_size:
        with path.open(newline="", encoding="utf-8") as source:
            reader = csv.DictReader(source)
            fields = tuple(reader.fieldnames or ())
            existing = list(reader)
        if fields != RESULT_FIELDS:
            raise ValueError(f"result CSV has an incompatible header: {path}")

    key = (str(row["dataset"]), str(row["split_seed"]), str(row["training_seed"]))
    matches = [
        index
        for index, value in enumerate(existing)
        if (value["dataset"], value["split_seed"], value["training_seed"]) == key
    ]
    if matches and not overwrite:
        raise FileExistsError(f"result already exists for seed key {key}")
    serialized = {field: str(row[field]) for field in RESULT_FIELDS}
    if matches:
        existing[matches[0]] = serialized
        for index in reversed(matches[1:]):
            del existing[index]
    else:
        existing.append(serialized)

    with path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        writer.writerows(existing)


def train_matched_backbone(
    *,
    dataset_path: Path = DEFAULT_DATASET,
    split_path: Path = DEFAULT_SPLIT,
    checkpoint_path: Path = DEFAULT_CHECKPOINT,
    results_path: Path = DEFAULT_RESULTS,
    representations_path: Path = DEFAULT_REPRESENTATIONS,
    structural_results_path: Path = MATCHED_RESULTS,
    epochs: int = 5,
    batch_size: int = 256,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 17,
    threads: int = 4,
    overwrite: bool = False,
) -> dict[str, float | int | str]:
    if epochs < 1 or batch_size < 1 or threads < 1:
        raise ValueError("epochs, batch_size, and threads must be positive")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be positive and finite")
    if not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("weight_decay must be nonnegative and finite")
    dataset_path = dataset_path.expanduser()
    split_path = split_path.expanduser()
    checkpoint_path = checkpoint_path.expanduser()
    results_path = results_path.expanduser()
    representations_path = representations_path.expanduser()
    structural_results_path = structural_results_path.expanduser()
    if checkpoint_path.exists() and not overwrite:
        raise FileExistsError(f"checkpoint already exists: {checkpoint_path}")
    if results_path.exists() and results_path.stat().st_size:
        with results_path.open(newline="", encoding="utf-8") as source:
            fields = tuple(next(csv.reader(source), []))
        if fields != RESULT_FIELDS:
            raise ValueError(f"result CSV has an incompatible header: {results_path}")
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    train_images, train_labels, test_images, test_labels = load_local_mnist(
        dataset_path
    )
    train_indices, validation_indices, split_seed = load_mnist_split(
        split_path, train_labels.numpy()
    )
    structural_probe_accuracy = _read_structural_probe_accuracy(
        structural_results_path, seed, split_seed
    )
    train_index_tensor = torch.from_numpy(train_indices)
    validation_index_tensor = torch.from_numpy(validation_indices)
    fit_images = train_images[train_index_tensor]
    fit_labels = train_labels[train_index_tensor]
    validation_images = train_images[validation_index_tensor]
    validation_labels = train_labels[validation_index_tensor]

    model = MNISTMatchedBackboneClassifier()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    generator = torch.Generator(device="cpu").manual_seed(seed)
    best_validation_accuracy = -1.0
    best_epoch = 0
    started = time.monotonic()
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
            count = indices.numel()
            loss_sum += float(loss.detach()) * count
            processed += count
        validation_accuracy = evaluate_accuracy(
            model, validation_images, validation_labels, batch_size
        )
        print(
            f"epoch {epoch}/{epochs}: train_loss={loss_sum / processed:.5f}, "
            f"validation_accuracy={validation_accuracy:.4%}"
        )
        if validation_accuracy > best_validation_accuracy:
            best_validation_accuracy = validation_accuracy
            best_epoch = epoch
            save_matched_backbone_checkpoint(
                checkpoint_path,
                model,
                {
                    "dataset": "MNIST",
                    "architecture": model.ARCHITECTURE,
                    "seed": seed,
                    "split_seed": split_seed,
                    "train_examples": int(fit_images.shape[0]),
                    "validation_examples": int(validation_images.shape[0]),
                    "test_examples": int(test_images.shape[0]),
                    "best_epoch": best_epoch,
                    "best_validation_accuracy": best_validation_accuracy,
                    "epochs_requested": epochs,
                    "batch_size": batch_size,
                    "optimizer": "AdamW",
                    "learning_rate": learning_rate,
                    "weight_decay": weight_decay,
                    "preprocessing": "native 28x28 grayscale, float32 in [0,1], no augmentation",
                    "split_manifest": str(split_path.resolve()),
                },
            )

    training_seconds = time.monotonic() - started
    best_model, metadata = load_matched_backbone_checkpoint(checkpoint_path)
    if (
        int(metadata.get("seed", -1)) != seed
        or int(metadata.get("split_seed", -1)) != split_seed
        or int(metadata.get("best_epoch", -1)) != best_epoch
    ):
        raise ValueError("reloaded checkpoint metadata does not match the run")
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
    representation_metadata = {
        "dataset": "MNIST",
        "architecture": model.ARCHITECTURE,
        "seed": seed,
        "split_seed": split_seed,
        "best_epoch": best_epoch,
        "checkpoint": str(checkpoint_path.resolve()),
        "split_manifest": str(split_path.resolve()),
    }
    test_accuracy = save_test_representations(
        best_model,
        test_images,
        test_labels,
        representations_path,
        batch_size,
        representation_metadata,
    )
    delta = (test_accuracy - structural_probe_accuracy) * 100
    result: dict[str, object] = {
        "dataset": "MNIST",
        "architecture": model.ARCHITECTURE,
        "split_seed": split_seed,
        "training_seed": seed,
        "train_examples": int(fit_labels.shape[0]),
        "validation_examples": int(validation_labels.shape[0]),
        "test_examples": int(test_labels.shape[0]),
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "best_epoch": best_epoch,
        "best_validation_accuracy": f"{best_validation_accuracy:.8f}",
        "reloaded_test_accuracy": f"{test_accuracy:.8f}",
        "structural_probe_test_accuracy": f"{structural_probe_accuracy:.8f}",
        "accuracy_delta_vs_structural_probe_pp": f"{delta:.4f}",
        "parameter_count": sum(
            parameter.numel() for parameter in best_model.parameters()
        ),
        "training_seconds": f"{training_seconds:.2f}",
        "split_manifest": str(split_path.resolve()),
        "checkpoint": str(checkpoint_path.resolve()),
    }
    _append_result(results_path, result, overwrite=overwrite)
    print(
        f"same-backbone supervised MNIST: test={test_accuracy:.4%}; "
        f"structural probe={structural_probe_accuracy:.4%}; "
        f"delta={delta:+.2f} pp; checkpoint={checkpoint_path}"
    )
    return {
        "reloaded_test_accuracy": test_accuracy,
        "structural_probe_test_accuracy": structural_probe_accuracy,
        "accuracy_delta_vs_structural_probe_pp": delta,
        "training_seconds": training_seconds,
        "checkpoint": str(checkpoint_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--split-manifest", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--results-csv", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--representations", type=Path, default=DEFAULT_REPRESENTATIONS)
    parser.add_argument(
        "--structural-results-csv", type=Path, default=MATCHED_RESULTS
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    train_matched_backbone(
        dataset_path=args.dataset,
        split_path=args.split_manifest,
        checkpoint_path=args.checkpoint,
        results_path=args.results_csv,
        representations_path=args.representations,
        structural_results_path=args.structural_results_csv,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        seed=args.seed,
        threads=args.threads,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
