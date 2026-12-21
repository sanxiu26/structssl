"""Compare structural and supervised MNIST features on the official test set."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from structural_learning.model import MNISTStructuralEncoder, load_checkpoint
from structural_learning.train_mnist import load_local_mnist, train_linear_probe

from .analysis import between_class_variance_ratio
from .supervised_models import (
    MNISTMatchedBackboneClassifier,
    load_matched_backbone_checkpoint,
)
from .train_mnist_matched_structural import load_mnist_split


ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = Path.home() / ".keras" / "datasets" / "mnist.npz"
DEFAULT_SPLIT = ROOT / "splits" / "mnist_seed17.csv"
DEFAULT_STRUCTURAL_CHECKPOINT = (
    ROOT / "checkpoints" / "structural" / "mnist" / "seed_17.pt"
)
DEFAULT_SUPERVISED_CHECKPOINT = (
    ROOT / "checkpoints" / "supervised" / "mnist_matched_backbone" / "seed_17.pt"
)
DEFAULT_STRUCTURAL_REPRESENTATIONS = (
    ROOT / "representations" / "mnist_seed17_matched.npz"
)
DEFAULT_SUPERVISED_REPRESENTATIONS = (
    ROOT / "representations" / "mnist_seed17_matched_backbone.npz"
)
DEFAULT_STRUCTURAL_RESULTS = ROOT / "results" / "mnist_matched_comparison.csv"
DEFAULT_OUTPUT = ROOT / "results" / "mnist_matched_representation_comparison.csv"
FIELDS = (
    "dataset",
    "split_seed",
    "training_seed",
    "train_examples",
    "test_examples",
    "feature_dimensions",
    "structural_linear_probe_test_accuracy",
    "supervised_direct_test_accuracy",
    "supervised_linear_probe_test_accuracy",
    "supervised_probe_delta_vs_structural_pp",
    "structural_embedding_between_class_variance_ratio",
    "supervised_embedding_between_class_variance_ratio",
    "linear_cka_between_test_embeddings",
    "structural_probe_macro_accuracy",
    "supervised_classifier_macro_accuracy",
    *(f"structural_probe_digit_{digit}_accuracy" for digit in range(10)),
    *(f"supervised_classifier_digit_{digit}_accuracy" for digit in range(10)),
    "structural_checkpoint",
    "supervised_checkpoint",
    "structural_representation_file",
    "supervised_representation_file",
)


@torch.no_grad()
def _extract_embeddings(
    model: nn.Module, images: Tensor, batch_size: int
) -> Tensor:
    model.eval()
    batches = []
    for start in range(0, images.shape[0], batch_size):
        image_batch = images[start : start + batch_size]
        if isinstance(model, MNISTStructuralEncoder):
            _, _, features = model(image_batch)
            batches.append(features.flatten(start_dim=1).cpu())
        elif isinstance(model, MNISTMatchedBackboneClassifier):
            batches.append(model.forward_features(image_batch).cpu())
        else:
            raise TypeError(f"unsupported MNIST encoder type: {type(model).__name__}")
    return torch.cat(batches)


def _linear_cka(left: np.ndarray, right: np.ndarray) -> float:
    x = np.asarray(left, dtype=np.float32)
    y = np.asarray(right, dtype=np.float32)
    if x.ndim != 2 or y.ndim != 2 or x.shape[0] == 0 or x.shape[0] != y.shape[0]:
        raise ValueError("CKA inputs must be non-empty matrices with matching rows")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("CKA inputs must be finite")
    x = x - x.mean(axis=0, keepdims=True)
    y = y - y.mean(axis=0, keepdims=True)
    cross = x.T @ y
    x_gram = x.T @ x
    y_gram = y.T @ y
    denominator = np.linalg.norm(x_gram, ord="fro") * np.linalg.norm(
        y_gram, ord="fro"
    )
    if denominator == 0:
        raise ValueError("CKA is undefined for a constant feature matrix")
    return float(np.square(cross).sum() / denominator)


def _accuracy_by_class(
    predictions: np.ndarray, labels: np.ndarray
) -> dict[int, float]:
    if predictions.ndim != 1 or labels.ndim != 1 or predictions.shape != labels.shape:
        raise ValueError("predictions and labels must be matching one-dimensional arrays")
    if not np.isfinite(predictions).all() or not np.isfinite(labels).all():
        raise ValueError("predictions and labels must be finite")
    return {
        int(label): float(np.mean(predictions[labels == label] == label))
        for label in np.unique(labels)
    }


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
            f"expected one structural MNIST result for seed {seed}, found {len(matches)}"
        )
    return float(matches[0]["trained_structural_probe_test_accuracy"])


def _write_comparison(
    path: Path, row: dict[str, object], *, overwrite: bool
) -> None:
    rows = []
    if path.exists() and path.stat().st_size:
        with path.open(newline="", encoding="utf-8") as source:
            reader = csv.DictReader(source)
            if tuple(reader.fieldnames or ()) != FIELDS:
                raise ValueError(f"comparison CSV has an incompatible header: {path}")
            rows = list(reader)
    key = (str(row["dataset"]), str(row["split_seed"]), str(row["training_seed"]))
    matches = [
        index
        for index, existing in enumerate(rows)
        if (
            existing["dataset"],
            existing["split_seed"],
            existing["training_seed"],
        )
        == key
    ]
    if matches and not overwrite:
        raise FileExistsError(
            f"comparison already contains dataset/split/training seed {key}"
        )
    if matches:
        rows[matches[0]] = {field: str(row[field]) for field in FIELDS}
    else:
        rows.append({field: str(row[field]) for field in FIELDS})
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def compare(
    *,
    dataset_path: Path = DEFAULT_DATASET,
    split_path: Path = DEFAULT_SPLIT,
    structural_checkpoint_path: Path = DEFAULT_STRUCTURAL_CHECKPOINT,
    supervised_checkpoint_path: Path = DEFAULT_SUPERVISED_CHECKPOINT,
    structural_representations_path: Path = DEFAULT_STRUCTURAL_REPRESENTATIONS,
    supervised_representations_path: Path = DEFAULT_SUPERVISED_REPRESENTATIONS,
    structural_results_path: Path = DEFAULT_STRUCTURAL_RESULTS,
    output_path: Path = DEFAULT_OUTPUT,
    batch_size: int = 256,
    probe_epochs: int = 10,
    seed: int = 17,
    threads: int = 4,
    overwrite: bool = False,
) -> dict[str, object]:
    if batch_size < 1 or probe_epochs < 1 or threads < 1:
        raise ValueError("batch_size, probe_epochs, and threads must be positive")
    paths = [
        dataset_path,
        split_path,
        structural_checkpoint_path,
        supervised_checkpoint_path,
        structural_representations_path,
        supervised_representations_path,
        structural_results_path,
    ]
    paths = [path.expanduser() for path in paths]
    (
        dataset_path,
        split_path,
        structural_checkpoint_path,
        supervised_checkpoint_path,
        structural_representations_path,
        supervised_representations_path,
        structural_results_path,
    ) = paths
    output_path = output_path.expanduser()
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"required comparison input not found: {path}")

    torch.set_num_threads(threads)
    train_images, train_labels, test_images, test_labels = load_local_mnist(
        dataset_path
    )
    train_indices, _, split_seed = load_mnist_split(
        split_path, train_labels.numpy()
    )
    structural_model, structural_metadata = load_checkpoint(structural_checkpoint_path)
    supervised_model, supervised_metadata = load_matched_backbone_checkpoint(
        supervised_checkpoint_path
    )
    for name, metadata in (
        ("structural", structural_metadata),
        ("supervised", supervised_metadata),
    ):
        if (
            metadata.get("dataset") != "MNIST"
            or int(metadata.get("seed", -1)) != seed
            or int(metadata.get("split_seed", -1)) != split_seed
            or int(metadata.get("train_examples", -1)) != len(train_indices)
        ):
            raise ValueError(f"{name} checkpoint does not match the MNIST run")

    with np.load(structural_representations_path, allow_pickle=False) as data:
        structural_test_features = data["structural_test_embeddings"].copy()
        structural_labels = data["test_labels"].copy()
        structural_seed = int(data["training_seed"].item())
        structural_split_seed = int(data["split_seed"].item())
        structural_probe_weight = data["trained_structural_probe_weight"].copy()
        structural_probe_bias = data["trained_structural_probe_bias"].copy()
        structural_probe_mean = data["trained_structural_probe_mean"].copy()
        structural_probe_scale = data["trained_structural_probe_scale"].copy()
    with np.load(supervised_representations_path, allow_pickle=False) as data:
        supervised_test_features = data["test_features"].copy()
        supervised_logits = data["test_logits"].copy()
        supervised_labels = data["test_labels"].copy()
        supervised_representation_metadata = json.loads(
            str(data["metadata"].item())
        )

    expected_labels = test_labels.numpy()
    if (
        not np.array_equal(structural_labels, expected_labels)
        or not np.array_equal(supervised_labels, expected_labels)
        or structural_seed != seed
        or structural_split_seed != split_seed
    ):
        raise ValueError("saved representations do not use the requested MNIST test split")
    if (
        supervised_representation_metadata.get("seed") != seed
        or supervised_representation_metadata.get("split_seed") != split_seed
        or supervised_representation_metadata.get("checkpoint")
        != str(supervised_checkpoint_path.resolve())
    ):
        raise ValueError("supervised representation metadata does not match its checkpoint")
    feature_shape = (len(test_labels), 32 * 7 * 7)
    if (
        structural_test_features.shape != feature_shape
        or supervised_test_features.shape != feature_shape
        or supervised_logits.shape != (len(test_labels), 10)
        or structural_probe_weight.shape != (10, feature_shape[1])
        or structural_probe_bias.shape != (10,)
        or structural_probe_mean.shape != (1, feature_shape[1])
        or structural_probe_scale.shape != (1, feature_shape[1])
    ):
        raise ValueError("saved feature or probe arrays have incompatible shapes")
    if not all(
        np.isfinite(array).all()
        for array in (
            structural_test_features,
            supervised_test_features,
            supervised_logits,
            structural_probe_weight,
            structural_probe_bias,
            structural_probe_mean,
            structural_probe_scale,
        )
    ):
        raise ValueError("saved feature or probe arrays contain non-finite values")
    if np.any(structural_probe_scale <= 0):
        raise ValueError("saved structural probe scale must be positive")

    test_image_features = _extract_embeddings(
        structural_model, test_images, batch_size
    ).numpy()
    if not np.allclose(
        test_image_features, structural_test_features, rtol=1e-5, atol=1e-6
    ):
        raise ValueError("structural checkpoint features differ from saved test features")
    reloaded_supervised_features = _extract_embeddings(
        supervised_model, test_images, batch_size
    ).numpy()
    if not np.allclose(
        reloaded_supervised_features,
        supervised_test_features,
        rtol=1e-5,
        atol=1e-6,
    ):
        raise ValueError("supervised checkpoint features differ from saved test features")
    reloaded_supervised_logits = (
        supervised_model.classifier(torch.from_numpy(reloaded_supervised_features))
        .detach()
        .numpy()
    )
    if not np.allclose(
        reloaded_supervised_logits, supervised_logits, rtol=1e-5, atol=1e-5
    ):
        raise ValueError("supervised checkpoint logits differ from saved test logits")

    fit_images = train_images[torch.from_numpy(train_indices)]
    fit_labels = train_labels[torch.from_numpy(train_indices)]
    supervised_train_features = _extract_embeddings(
        supervised_model, fit_images, batch_size
    )
    supervised_probe_accuracy = train_linear_probe(
        supervised_train_features,
        fit_labels,
        torch.from_numpy(supervised_test_features),
        test_labels,
        epochs=probe_epochs,
        batch_size=batch_size,
        seed=seed,
    )

    saved_structural_probe_logits = (
        (structural_test_features - structural_probe_mean)
        / structural_probe_scale
    ) @ structural_probe_weight.T + structural_probe_bias
    saved_structural_probe_accuracy = float(
        np.mean(saved_structural_probe_logits.argmax(axis=1) == expected_labels)
    )
    recorded_structural_accuracy = _read_structural_probe_accuracy(
        structural_results_path, seed, split_seed
    )
    if abs(saved_structural_probe_accuracy - recorded_structural_accuracy) > 1e-8:
        raise ValueError(
            "saved structural probe accuracy differs from the matched experiment result"
        )
    structural_probe_accuracy = saved_structural_probe_accuracy

    structural_predictions = saved_structural_probe_logits.argmax(axis=1)
    supervised_predictions = supervised_logits.argmax(axis=1)
    structural_class_accuracy = _accuracy_by_class(
        structural_predictions, expected_labels
    )
    supervised_class_accuracy = _accuracy_by_class(
        supervised_predictions, expected_labels
    )
    if set(structural_class_accuracy) != set(range(10)) or set(
        supervised_class_accuracy
    ) != set(range(10)):
        raise ValueError("the MNIST test split must contain all ten classes")

    direct_accuracy = float(np.mean(supervised_predictions == expected_labels))
    row: dict[str, object] = {
        "dataset": "MNIST",
        "split_seed": split_seed,
        "training_seed": seed,
        "train_examples": len(fit_labels),
        "test_examples": len(test_labels),
        "feature_dimensions": feature_shape[1],
        "structural_linear_probe_test_accuracy": f"{structural_probe_accuracy:.6f}",
        "supervised_direct_test_accuracy": f"{direct_accuracy:.6f}",
        "supervised_linear_probe_test_accuracy": f"{supervised_probe_accuracy:.6f}",
        "supervised_probe_delta_vs_structural_pp": (
            f"{(supervised_probe_accuracy - structural_probe_accuracy) * 100:.4f}"
        ),
        "structural_embedding_between_class_variance_ratio": (
            f"{between_class_variance_ratio(structural_test_features, expected_labels):.6f}"
        ),
        "supervised_embedding_between_class_variance_ratio": (
            f"{between_class_variance_ratio(supervised_test_features, expected_labels):.6f}"
        ),
        "linear_cka_between_test_embeddings": (
            f"{_linear_cka(structural_test_features, supervised_test_features):.6f}"
        ),
        "structural_probe_macro_accuracy": (
            f"{np.mean(list(structural_class_accuracy.values())):.6f}"
        ),
        "supervised_classifier_macro_accuracy": (
            f"{np.mean(list(supervised_class_accuracy.values())):.6f}"
        ),
        **{
            f"structural_probe_digit_{digit}_accuracy": (
                f"{structural_class_accuracy[digit]:.6f}"
            )
            for digit in range(10)
        },
        **{
            f"supervised_classifier_digit_{digit}_accuracy": (
                f"{supervised_class_accuracy[digit]:.6f}"
            )
            for digit in range(10)
        },
        "structural_checkpoint": str(structural_checkpoint_path.resolve()),
        "supervised_checkpoint": str(supervised_checkpoint_path.resolve()),
        "structural_representation_file": str(
            structural_representations_path.resolve()
        ),
        "supervised_representation_file": str(
            supervised_representations_path.resolve()
        ),
    }
    _write_comparison(output_path, row, overwrite=overwrite)
    print(
        f"structural probe={structural_probe_accuracy:.4%}; "
        f"supervised probe={supervised_probe_accuracy:.4%}; "
        f"supervised direct={direct_accuracy:.4%}; "
        f"linear CKA={row['linear_cka_between_test_embeddings']}; "
        f"comparison={output_path}"
    )
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--split-manifest", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument(
        "--structural-checkpoint", type=Path, default=DEFAULT_STRUCTURAL_CHECKPOINT
    )
    parser.add_argument(
        "--supervised-checkpoint", type=Path, default=DEFAULT_SUPERVISED_CHECKPOINT
    )
    parser.add_argument(
        "--structural-representations",
        type=Path,
        default=DEFAULT_STRUCTURAL_REPRESENTATIONS,
    )
    parser.add_argument(
        "--supervised-representations",
        type=Path,
        default=DEFAULT_SUPERVISED_REPRESENTATIONS,
    )
    parser.add_argument(
        "--structural-results-csv",
        type=Path,
        default=DEFAULT_STRUCTURAL_RESULTS,
    )
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--probe-epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    compare(
        dataset_path=args.dataset,
        split_path=args.split_manifest,
        structural_checkpoint_path=args.structural_checkpoint,
        supervised_checkpoint_path=args.supervised_checkpoint,
        structural_representations_path=args.structural_representations,
        supervised_representations_path=args.supervised_representations,
        structural_results_path=args.structural_results_csv,
        output_path=args.output_csv,
        batch_size=args.batch_size,
        probe_epochs=args.probe_epochs,
        seed=args.seed,
        threads=args.threads,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
