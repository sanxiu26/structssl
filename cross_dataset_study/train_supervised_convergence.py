"""Train matched supervised CNNs and retain validation curves and best checkpoints."""

from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from structural_learning.train_mnist import load_local_mnist

from .cifar10_models import Cifar10MatchedClassifier
from .fashion_models import FashionMatchedBackboneClassifier
from .supervised_models import MNISTMatchedBackboneClassifier
from .svhn_models import SVHNMatchedClassifier
from .train_cifar10_matched import (
    DEFAULT_DATASET as DEFAULT_CIFAR10_DATASET,
    _load_cifar10,
    _random_crop_flip,
)
from .train_fashion_matched import (
    DEFAULT_DATASET as DEFAULT_FASHION_DATASET,
    load_local_fashion_mnist,
)
from .train_mnist_matched_structural import DEFAULT_DATASET as DEFAULT_MNIST_DATASET
from .train_svhn_matched import (
    DEFAULT_DATASET as DEFAULT_SVHN_DATASET,
    load_local_svhn,
)


ROOT = Path(__file__).resolve().parent
DATASETS = ("MNIST", "Fashion-MNIST", "CIFAR-10", "SVHN")
DEFAULT_SPLITS = {
    "MNIST": ROOT / "splits" / "mnist_seed17.csv",
    "Fashion-MNIST": ROOT / "splits" / "fashion_mnist_seed17.csv",
    "CIFAR-10": ROOT / "splits" / "cifar10_seed17.csv",
    "SVHN": ROOT / "splits" / "svhn_seed17.csv",
}
DEFAULT_DATASETS = {
    "MNIST": DEFAULT_MNIST_DATASET,
    "Fashion-MNIST": DEFAULT_FASHION_DATASET,
    "CIFAR-10": DEFAULT_CIFAR10_DATASET,
    "SVHN": DEFAULT_SVHN_DATASET,
}
DEFAULT_OUTPUT = ROOT / "results" / "supervised_convergence"
CURVE_FIELDS = (
    "dataset",
    "seed",
    "epoch",
    "learning_rate",
    "train_loss",
    "train_accuracy",
    "validation_loss",
    "validation_accuracy",
    "epoch_seconds",
)
SUMMARY_FIELDS = (
    "dataset",
    "architecture",
    "seed",
    "train_examples",
    "validation_examples",
    "test_examples",
    "epochs_completed",
    "best_epoch",
    "best_validation_accuracy",
    "best_validation_loss",
    "test_accuracy_at_best_validation",
    "batch_size",
    "learning_rate",
    "weight_decay",
    "augmentation",
    "checkpoint",
    "curve_csv",
)


def _read_split(
    path: Path, labels: Tensor, expected_train: int, expected_validation: int
) -> tuple[np.ndarray, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"split manifest not found: {path}")
    with path.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    labels_array = labels.numpy()
    if len(rows) != labels_array.size:
        raise ValueError(f"split manifest row count does not match labels: {path}")
    indices = np.asarray([int(row["row_index"]) for row in rows], dtype=np.int64)
    if not np.array_equal(np.sort(indices), np.arange(labels_array.size)):
        raise ValueError(f"split manifest must cover each training example once: {path}")
    if any(int(row["label"]) != int(labels_array[index]) for row, index in zip(rows, indices)):
        raise ValueError(f"split manifest labels do not match dataset: {path}")
    seeds = {int(row["seed"]) for row in rows}
    if len(seeds) != 1:
        raise ValueError(f"split manifest contains multiple seeds: {path}")
    train_indices = np.asarray(
        [int(row["row_index"]) for row in rows if row["split"] == "train"],
        dtype=np.int64,
    )
    validation_indices = np.asarray(
        [int(row["row_index"]) for row in rows if row["split"] == "validation"],
        dtype=np.int64,
    )
    if (
        train_indices.size != expected_train
        or validation_indices.size != expected_validation
    ):
        raise ValueError(f"split manifest has unexpected partition sizes: {path}")
    return train_indices, validation_indices


def _load_data(
    dataset: str, dataset_path: Path
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    if dataset == "MNIST":
        return load_local_mnist(dataset_path)
    if dataset == "Fashion-MNIST":
        return load_local_fashion_mnist(dataset_path)
    if dataset == "CIFAR-10":
        train_images, train_labels, test_images, test_labels, _ = _load_cifar10(
            dataset_path
        )
        return train_images, train_labels, test_images, test_labels
    if dataset == "SVHN":
        return load_local_svhn(dataset_path)
    raise ValueError(f"unsupported dataset: {dataset}")


def _build_model(dataset: str) -> nn.Module:
    models: dict[str, type[nn.Module]] = {
        "MNIST": MNISTMatchedBackboneClassifier,
        "Fashion-MNIST": FashionMatchedBackboneClassifier,
        "CIFAR-10": Cifar10MatchedClassifier,
        "SVHN": SVHNMatchedClassifier,
    }
    return models[dataset]()


@torch.no_grad()
def _evaluate(
    model: nn.Module, images: Tensor, labels: Tensor, batch_size: int
) -> tuple[float, float]:
    model.eval()
    loss_sum = 0.0
    correct = 0
    for start in range(0, labels.shape[0], batch_size):
        end = start + batch_size
        logits = model(images[start:end])
        targets = labels[start:end]
        loss_sum += float(F.cross_entropy(logits, targets, reduction="sum"))
        correct += int((logits.argmax(dim=1) == targets).sum())
    return loss_sum / labels.shape[0], correct / labels.shape[0]


def _append_rows(path: Path, fields: tuple[str, ...], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def train_convergence(
    *,
    dataset: str,
    dataset_path: Path = DEFAULT_DATASETS["MNIST"],
    split_path: Path | None = None,
    output_dir: Path = DEFAULT_OUTPUT,
    epochs: int = 80,
    batch_size: int = 256,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 17,
    threads: int = 2,
    overwrite: bool = False,
) -> dict[str, float | int | str]:
    if dataset not in DATASETS:
        raise ValueError(f"dataset must be one of {DATASETS}")
    if epochs < 1 or batch_size < 1 or threads < 1:
        raise ValueError("epochs, batch_size, and threads must be positive")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be positive and finite")
    if not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("weight_decay must be nonnegative and finite")

    slug = dataset.lower().replace("-", "_")
    split_file = split_path or DEFAULT_SPLITS[dataset]
    curve_path = output_dir / f"{slug}_seed_{seed}_curve.csv"
    summary_path = output_dir / f"{slug}_seed_{seed}_summary.csv"
    checkpoint_path = output_dir / f"{slug}_seed_{seed}_best.pt"
    if not overwrite and any(path.exists() for path in (curve_path, summary_path, checkpoint_path)):
        raise FileExistsError(
            f"convergence outputs already exist for {dataset}; choose another output "
            "directory or pass --overwrite"
        )

    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    train_images, train_labels, test_images, test_labels = _load_data(
        dataset, dataset_path.expanduser()
    )
    if dataset == "SVHN":
        expected_train, expected_validation = 65931, 7326
    elif dataset == "CIFAR-10":
        expected_train, expected_validation = 45000, 5000
    else:
        expected_train, expected_validation = 55000, 5000
    train_indices, validation_indices = _read_split(
        split_file, train_labels, expected_train, expected_validation
    )
    train_index = torch.from_numpy(train_indices)
    validation_index = torch.from_numpy(validation_indices)
    fit_images, fit_labels = train_images[train_index], train_labels[train_index]
    validation_images = train_images[validation_index]
    validation_labels = train_labels[validation_index]

    model = _build_model(dataset)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    curve_rows: list[dict[str, object]] = []
    best_validation_accuracy = -1.0
    best_validation_loss = math.inf
    best_epoch = 0
    best_state: dict[str, Tensor] | None = None

    for epoch in range(1, epochs + 1):
        started = time.monotonic()
        model.train()
        order = torch.randperm(fit_labels.shape[0], generator=generator)
        loss_sum = 0.0
        correct = 0
        processed = 0
        current_lr = optimizer.param_groups[0]["lr"]
        for start in range(0, order.shape[0], batch_size):
            indices = order[start : start + batch_size]
            images = fit_images[indices]
            if dataset == "CIFAR-10":
                images = _random_crop_flip(images, generator)
            targets = fit_labels[indices]
            logits = model(images)
            loss = F.cross_entropy(logits, targets)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            count = targets.shape[0]
            loss_sum += float(loss.detach()) * count
            correct += int((logits.detach().argmax(dim=1) == targets).sum())
            processed += count

        validation_loss, validation_accuracy = _evaluate(
            model, validation_images, validation_labels, batch_size
        )
        scheduler.step()
        epoch_seconds = time.monotonic() - started
        train_loss = loss_sum / processed
        train_accuracy = correct / processed
        curve_rows.append(
            {
                "dataset": dataset,
                "seed": seed,
                "epoch": epoch,
                "learning_rate": f"{current_lr:.8g}",
                "train_loss": f"{train_loss:.8f}",
                "train_accuracy": f"{train_accuracy:.8f}",
                "validation_loss": f"{validation_loss:.8f}",
                "validation_accuracy": f"{validation_accuracy:.8f}",
                "epoch_seconds": f"{epoch_seconds:.2f}",
            }
        )
        print(
            f"{dataset} epoch {epoch}/{epochs}: train_acc={train_accuracy:.4%}, "
            f"val_acc={validation_accuracy:.4%}, val_loss={validation_loss:.5f}, "
            f"seconds={epoch_seconds:.1f}"
        )
        if (
            validation_accuracy > best_validation_accuracy
            or (
                math.isclose(validation_accuracy, best_validation_accuracy)
                and validation_loss < best_validation_loss
            )
        ):
            best_validation_accuracy = validation_accuracy
            best_validation_loss = validation_loss
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

    if best_state is None:
        raise RuntimeError("training completed without a best validation checkpoint")
    model.load_state_dict(best_state, strict=True)
    _, test_accuracy = _evaluate(model, test_images, test_labels, batch_size)
    augmentation = (
        "reflect-pad-4 random crop and horizontal flip"
        if dataset == "CIFAR-10"
        else "none"
    )
    metadata = {
        "dataset": dataset,
        "architecture": getattr(model, "ARCHITECTURE"),
        "seed": seed,
        "split_manifest": str(split_file.resolve()),
        "train_examples": int(fit_labels.shape[0]),
        "validation_examples": int(validation_labels.shape[0]),
        "test_examples": int(test_labels.shape[0]),
        "epochs": epochs,
        "best_epoch": best_epoch,
        "best_validation_accuracy": best_validation_accuracy,
        "best_validation_loss": best_validation_loss,
        "test_accuracy_at_best_validation": test_accuracy,
        "batch_size": batch_size,
        "optimizer": "AdamW",
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "scheduler": "CosineAnnealingLR",
        "augmentation": augmentation,
        "checkpoint_selection": "highest validation accuracy; tie broken by validation loss",
    }
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format_version": 1,
            "model_class": type(model).__name__,
            "architecture": getattr(model, "ARCHITECTURE"),
            "model_state_dict": best_state,
            "metadata": metadata,
        },
        checkpoint_path,
    )
    _append_rows(curve_path, CURVE_FIELDS, curve_rows)
    summary = {
        "dataset": dataset,
        "architecture": getattr(model, "ARCHITECTURE"),
        "seed": seed,
        "train_examples": int(fit_labels.shape[0]),
        "validation_examples": int(validation_labels.shape[0]),
        "test_examples": int(test_labels.shape[0]),
        "epochs_completed": epochs,
        "best_epoch": best_epoch,
        "best_validation_accuracy": f"{best_validation_accuracy:.8f}",
        "best_validation_loss": f"{best_validation_loss:.8f}",
        "test_accuracy_at_best_validation": f"{test_accuracy:.8f}",
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "augmentation": augmentation,
        "checkpoint": str(checkpoint_path.resolve()),
        "curve_csv": str(curve_path.resolve()),
    }
    _append_rows(summary_path, SUMMARY_FIELDS, [summary])
    return {
        "best_epoch": best_epoch,
        "best_validation_accuracy": best_validation_accuracy,
        "test_accuracy_at_best_validation": test_accuracy,
        "checkpoint": str(checkpoint_path),
        "curve_csv": str(curve_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--dataset-path", type=Path, default=None)
    parser.add_argument("--split-manifest", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    train_convergence(
        dataset=args.dataset,
        dataset_path=args.dataset_path or DEFAULT_DATASETS[args.dataset],
        split_path=args.split_manifest,
        output_dir=args.output_dir,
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
