"""Analyze MNIST label alignment for the matched-backbone classifier."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from structural_learning.train_mnist import load_local_mnist, train_linear_probe

from .analysis import (
    between_class_variance_ratio,
    image_structural_targets,
    structural_descriptors,
)
from .supervised_models import load_matched_backbone_checkpoint
from .train_mnist_matched_structural import load_mnist_split


ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = Path.home() / ".keras" / "datasets" / "mnist.npz"
DEFAULT_SPLIT = ROOT / "splits" / "mnist_seed17.csv"
DEFAULT_CHECKPOINT = (
    ROOT / "checkpoints" / "supervised" / "mnist_matched_backbone" / "seed_17.pt"
)
DEFAULT_REPRESENTATIONS = (
    ROOT / "representations" / "mnist_seed17_matched_backbone.npz"
)
DEFAULT_OUTPUT = ROOT / "results" / "mnist_matched_backbone_label_analysis.csv"
FIELDS = (
    "dataset",
    "architecture",
    "seed",
    "split_seed",
    "train_examples",
    "test_examples",
    "direct_classifier_test_accuracy",
    "frozen_linear_probe_test_accuracy",
    "embedding_between_class_variance_ratio",
    "target_energy_outer_label_separation",
    "target_positive_peak_label_separation",
    "target_negative_peak_label_separation",
    "target_pair_relation_label_separation",
    "macro_class_accuracy",
    *(f"digit_{digit}_accuracy" for digit in range(10)),
    "checkpoint",
    "representation_file",
)


@torch.no_grad()
def _extract_features(model, images: Tensor, batch_size: int) -> Tensor:
    model.eval()
    batches = [
        model.forward_features(images[start : start + batch_size]).cpu()
        for start in range(0, images.shape[0], batch_size)
    ]
    return torch.cat(batches)


def _per_class_accuracy(predictions: np.ndarray, labels: np.ndarray) -> dict[int, float]:
    predicted = np.asarray(predictions)
    targets = np.asarray(labels)
    if predicted.ndim != 1 or targets.ndim != 1 or predicted.shape != targets.shape:
        raise ValueError("predictions and labels must be matching one-dimensional arrays")
    if predicted.size == 0:
        raise ValueError("predictions and labels must be non-empty")
    if not np.isfinite(predicted).all() or not np.isfinite(targets).all():
        raise ValueError("predictions and labels must be finite")
    accuracies = {}
    for label in np.unique(targets):
        members = targets == label
        accuracies[int(label)] = float(np.mean(predicted[members] == targets[members]))
    return accuracies


def analyze(
    *,
    dataset_path: Path = DEFAULT_DATASET,
    split_path: Path = DEFAULT_SPLIT,
    checkpoint_path: Path = DEFAULT_CHECKPOINT,
    representations_path: Path = DEFAULT_REPRESENTATIONS,
    output_path: Path = DEFAULT_OUTPUT,
    batch_size: int = 256,
    probe_epochs: int = 10,
    seed: int = 17,
    threads: int = 4,
) -> dict[str, object]:
    if batch_size < 1 or probe_epochs < 1 or threads < 1:
        raise ValueError("batch_size, probe_epochs, and threads must be positive")
    dataset_path = dataset_path.expanduser()
    split_path = split_path.expanduser()
    checkpoint_path = checkpoint_path.expanduser()
    representations_path = representations_path.expanduser()
    output_path = output_path.expanduser()
    for path in (dataset_path, split_path, checkpoint_path, representations_path):
        if not path.is_file():
            raise FileNotFoundError(f"required analysis input not found: {path}")

    torch.set_num_threads(threads)
    train_images, train_labels, test_images, test_labels = load_local_mnist(
        dataset_path
    )
    train_indices, _, split_seed = load_mnist_split(
        split_path, train_labels.numpy()
    )
    model, checkpoint_metadata = load_matched_backbone_checkpoint(checkpoint_path)
    if (
        checkpoint_metadata.get("dataset") != "MNIST"
        or int(checkpoint_metadata.get("seed", -1)) != seed
        or int(checkpoint_metadata.get("split_seed", -1)) != split_seed
    ):
        raise ValueError("checkpoint metadata does not match the requested MNIST run")

    with np.load(representations_path, allow_pickle=False) as data:
        test_features = data["test_features"].copy()
        test_logits = data["test_logits"].copy()
        saved_labels = data["test_labels"].copy()
        representation_metadata = json.loads(str(data["metadata"].item()))
    if not np.array_equal(saved_labels, test_labels.numpy()):
        raise ValueError("saved test labels do not match the local MNIST test split")
    if (
        representation_metadata.get("seed") != seed
        or representation_metadata.get("split_seed") != split_seed
        or representation_metadata.get("checkpoint") != str(checkpoint_path.resolve())
    ):
        raise ValueError("representation metadata does not match the checkpoint run")
    if (
        test_features.shape != (len(test_labels), 32 * 7 * 7)
        or test_logits.shape != (len(test_labels), 10)
        or not np.isfinite(test_features).all()
        or not np.isfinite(test_logits).all()
    ):
        raise ValueError("saved test representation arrays have invalid shapes or values")

    train_index_tensor = torch.from_numpy(train_indices)
    probe_train_images = train_images[train_index_tensor]
    probe_train_labels = train_labels[train_index_tensor]
    train_features = _extract_features(model, probe_train_images, batch_size)
    probe_accuracy = train_linear_probe(
        train_features,
        probe_train_labels,
        torch.from_numpy(test_features),
        test_labels,
        epochs=probe_epochs,
        batch_size=batch_size,
        seed=seed,
    )

    predictions = test_logits.argmax(axis=1)
    class_accuracies = _per_class_accuracy(predictions, test_labels.numpy())
    if set(class_accuracies) != set(range(10)):
        raise ValueError("the MNIST test split must contain all ten classes")
    mass, orientation, valid = image_structural_targets(
        test_images.numpy(), grid_size=7
    )
    if not valid.all():
        raise ValueError("MNIST test split contains images without foreground energy")
    descriptors = structural_descriptors(mass, orientation)
    weighted_pair = np.concatenate(
        (
            descriptors.relative_difference
            * np.sqrt(descriptors.pair_weights),
            descriptors.cancellation * np.sqrt(descriptors.pair_weights),
        ),
        axis=1,
    )
    accuracy = float(np.mean(predictions == test_labels.numpy()))

    row: dict[str, object] = {
        "dataset": "MNIST",
        "architecture": model.ARCHITECTURE,
        "seed": seed,
        "split_seed": split_seed,
        "train_examples": len(probe_train_labels),
        "test_examples": len(test_labels),
        "direct_classifier_test_accuracy": f"{accuracy:.6f}",
        "frozen_linear_probe_test_accuracy": f"{probe_accuracy:.6f}",
        "embedding_between_class_variance_ratio": (
            f"{between_class_variance_ratio(test_features, test_labels.numpy()):.6f}"
        ),
        "target_energy_outer_label_separation": (
            f"{between_class_variance_ratio(descriptors.energy_outer, test_labels.numpy()):.6f}"
        ),
        "target_positive_peak_label_separation": (
            f"{between_class_variance_ratio(descriptors.positive_peak, test_labels.numpy()):.6f}"
        ),
        "target_negative_peak_label_separation": (
            f"{between_class_variance_ratio(descriptors.negative_peak, test_labels.numpy()):.6f}"
        ),
        "target_pair_relation_label_separation": (
            f"{between_class_variance_ratio(weighted_pair, test_labels.numpy()):.6f}"
        ),
        "macro_class_accuracy": f"{np.mean(list(class_accuracies.values())):.6f}",
        **{
            f"digit_{digit}_accuracy": f"{class_accuracies[digit]:.6f}"
            for digit in range(10)
        },
        "checkpoint": str(checkpoint_path.resolve()),
        "representation_file": str(representations_path.resolve()),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerow(row)
    print(
        f"direct test accuracy={accuracy:.4%}; frozen linear probe={probe_accuracy:.4%}; "
        f"embedding class variance ratio={row['embedding_between_class_variance_ratio']}; "
        f"analysis={output_path}"
    )
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--split-manifest", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--representations", type=Path, default=DEFAULT_REPRESENTATIONS)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--probe-epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    analyze(
        dataset_path=args.dataset,
        split_path=args.split_manifest,
        checkpoint_path=args.checkpoint,
        representations_path=args.representations,
        output_path=args.output_csv,
        batch_size=args.batch_size,
        probe_epochs=args.probe_epochs,
        seed=args.seed,
        threads=args.threads,
    )


if __name__ == "__main__":
    main()
