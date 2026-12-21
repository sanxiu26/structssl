"""Run a paired USPS structural and supervised experiment."""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.datasets import load_svmlight_file
from torch import Tensor
from torch.nn import functional as F

from structural_learning.model import MNISTStructuralEncoder, load_checkpoint, save_checkpoint
from structural_learning.train_mnist import train_structural

from .analysis import (
    between_class_variance_ratio,
    image_structural_targets,
    structural_descriptors,
)
from .compare_mnist_matched_representations import (
    _accuracy_by_class,
    _linear_cka,
)
from .train_mnist_matched_structural import (
    _extract_structural,
    _fit_probe,
    _probe_accuracy,
)
from .train_mnist_supervised import save_split_manifest, stratified_mnist_split
from .usps_models import (
    USPSMatchedBackboneClassifier,
    load_usps_checkpoint,
    save_usps_checkpoint,
)


ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = Path.home() / ".keras" / "datasets" / "usps"
DEFAULT_SPLIT = ROOT / "splits" / "usps_seed17.csv"
DEFAULT_RESULTS = ROOT / "results" / "usps_matched_comparison.csv"
DEFAULT_CHECKPOINTS = ROOT / "checkpoints" / "usps"
DEFAULT_REPRESENTATIONS = ROOT / "representations" / "usps"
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
    "probe_epochs",
    "best_epoch",
    "best_validation_accuracy",
    "supervised_direct_test_accuracy",
    "supervised_linear_probe_test_accuracy",
    "structural_probe_macro_accuracy",
    "supervised_classifier_macro_accuracy",
    "structural_loss_last_epoch",
    "structural_validation_probe_accuracy",
    "structural_linear_probe_test_accuracy",
    "supervised_probe_delta_vs_structural_pp",
    "structural_embedding_between_class_variance_ratio",
    "supervised_embedding_between_class_variance_ratio",
    "target_energy_outer_label_separation",
    "target_positive_peak_label_separation",
    "target_negative_peak_label_separation",
    "target_pair_relation_label_separation",
    "linear_cka_between_test_embeddings",
    "structural_checkpoint",
    "supervised_checkpoint",
    "structural_representation_file",
    "supervised_representation_file",
    "split_manifest",
)


def _read_usps_split(path: Path, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    with path.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    if len(rows) != labels.size:
        raise ValueError("USPS split manifest row count does not match training data")
    row_indices = np.asarray([int(row["row_index"]) for row in rows], dtype=np.int64)
    if not np.array_equal(np.sort(row_indices), np.arange(labels.size)):
        raise ValueError("USPS split manifest must cover every training row once")
    if any(int(row["label"]) != int(labels[int(row["row_index"])]) for row in rows):
        raise ValueError("USPS split manifest labels do not match the local data")
    split_seeds = {int(row["seed"]) for row in rows}
    if len(split_seeds) != 1:
        raise ValueError("USPS split manifest contains multiple split seeds")
    train_indices = np.asarray(
        [int(row["row_index"]) for row in rows if row["split"] == "train"],
        dtype=np.int64,
    )
    validation_indices = np.asarray(
        [int(row["row_index"]) for row in rows if row["split"] == "validation"],
        dtype=np.int64,
    )
    if train_indices.size + validation_indices.size != labels.size:
        raise ValueError("USPS split manifest has invalid split names")
    return train_indices, validation_indices, split_seeds.pop()


def _load_svmlight_images(path: Path) -> tuple[Tensor, Tensor]:
    if not path.is_file():
        raise FileNotFoundError(f"USPS split file not found: {path}")
    features, source_labels = load_svmlight_file(path, n_features=256)
    values = features.toarray().astype(np.float32, copy=False)
    if values.ndim != 2 or values.shape[1] != 256 or values.shape[0] == 0:
        raise ValueError(f"USPS features must have shape [N, 256]: {path}")
    if (
        not np.isfinite(values).all()
        or values.min() < -1.00001
        or values.max() > 1.00001
    ):
        raise ValueError("USPS pixel features must be finite values in [-1, 1]")
    if (
        not np.isfinite(source_labels).all()
        or not np.equal(source_labels, np.floor(source_labels)).all()
        or np.any(source_labels < 1)
        or np.any(source_labels > 10)
    ):
        raise ValueError("USPS labels must be integer source IDs in [1, 10]")
    images = torch.from_numpy(((values + 1.0) * 0.5).reshape(-1, 1, 16, 16))
    labels = torch.from_numpy(source_labels.astype(np.int64) % 10)
    return images, labels


def load_local_usps(root: Path) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    if not root.is_dir():
        raise FileNotFoundError(f"USPS directory not found: {root}")
    return (
        *_load_svmlight_images(root / "usps.bz2"),
        *_load_svmlight_images(root / "usps.t.bz2"),
    )


@torch.no_grad()
def _extract_supervised(
    model: USPSMatchedBackboneClassifier,
    images: Tensor,
    batch_size: int,
) -> tuple[Tensor, Tensor]:
    model.eval()
    features, logits = [], []
    for start in range(0, images.shape[0], batch_size):
        batch_features = model.forward_features(images[start : start + batch_size])
        features.append(batch_features.cpu())
        logits.append(model.classifier(batch_features).cpu())
    return torch.cat(features), torch.cat(logits)


@torch.no_grad()
def _evaluate_accuracy(model, images: Tensor, labels: Tensor, batch_size: int) -> float:
    model.eval()
    correct = 0
    for start in range(0, labels.shape[0], batch_size):
        end = start + batch_size
        correct += int(
            (model(images[start:end]).argmax(dim=1) == labels[start:end]).sum()
        )
    return correct / labels.shape[0]


def _append_result(
    path: Path, row: dict[str, object], *, overwrite: bool
) -> None:
    existing = []
    if path.exists() and path.stat().st_size:
        with path.open(newline="", encoding="utf-8") as source:
            reader = csv.DictReader(source)
            if tuple(reader.fieldnames or ()) != RESULT_FIELDS:
                raise ValueError(f"USPS results have an incompatible header: {path}")
            existing = list(reader)
    key = (str(row["dataset"]), str(row["split_seed"]), str(row["training_seed"]))
    matches = [
        index
        for index, value in enumerate(existing)
        if (value["dataset"], value["split_seed"], value["training_seed"]) == key
    ]
    if matches and not overwrite:
        raise FileExistsError(f"USPS result already exists for seed key {key}")
    serialized = {field: str(row[field]) for field in RESULT_FIELDS}
    if matches:
        existing[matches[0]] = serialized
    else:
        existing.append(serialized)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        writer.writerows(existing)


def run_seed(
    *,
    seed: int,
    split_seed: int = 17,
    dataset_root: Path = DEFAULT_DATASET,
    split_path: Path = DEFAULT_SPLIT,
    checkpoint_dir: Path = DEFAULT_CHECKPOINTS,
    representation_dir: Path = DEFAULT_REPRESENTATIONS,
    results_path: Path = DEFAULT_RESULTS,
    epochs: int = 10,
    batch_size: int = 128,
    probe_epochs: int = 10,
    validation_fraction: float = 0.2,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    threads: int = 4,
    overwrite: bool = False,
) -> dict[str, object]:
    if (
        seed < 0
        or split_seed < 0
        or epochs < 1
        or batch_size < 1
        or probe_epochs < 1
        or threads < 1
    ):
        raise ValueError("seeds must be nonnegative and all sizes must be positive")
    if not math.isfinite(validation_fraction) or not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be finite and between zero and one")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be positive and finite")
    if not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("weight_decay must be nonnegative and finite")
    dataset_root = dataset_root.expanduser()
    split_path = split_path.expanduser()
    checkpoint_dir = checkpoint_dir.expanduser()
    representation_dir = representation_dir.expanduser()
    results_path = results_path.expanduser()
    supervised_checkpoint = checkpoint_dir / "supervised" / f"seed_{seed}.pt"
    structural_checkpoint = checkpoint_dir / "structural" / f"seed_{seed}.pt"
    supervised_representation_path = representation_dir / f"supervised_seed_{seed}.npz"
    structural_representation_path = representation_dir / f"structural_seed_{seed}.npz"
    output_paths = (
        supervised_checkpoint,
        structural_checkpoint,
        supervised_representation_path,
        structural_representation_path,
    )
    existing_outputs = [path for path in output_paths if path.exists()]
    if existing_outputs and not overwrite:
        raise FileExistsError(
            f"USPS outputs already exist: {existing_outputs}; pass --overwrite"
        )

    torch.set_num_threads(threads)
    train_images, train_labels, test_images, test_labels = load_local_usps(dataset_root)
    validation_count = int(round(len(train_labels) * validation_fraction))
    if not split_path.exists():
        train_indices, validation_indices = stratified_mnist_split(
            train_labels.numpy(), validation_count, split_seed
        )
        save_split_manifest(
            split_path,
            train_labels.numpy(),
            train_indices,
            validation_indices,
            split_seed,
        )
    train_indices, validation_indices, actual_split_seed = _read_usps_split(
        split_path, train_labels.numpy()
    )
    if actual_split_seed != split_seed:
        raise ValueError("USPS split manifest uses a different split seed")
    if validation_indices.size != validation_count:
        raise ValueError(
            f"USPS split manifest has {validation_indices.size} validation rows; "
            f"expected {validation_count}"
        )
    train_index_tensor = torch.from_numpy(train_indices)
    validation_index_tensor = torch.from_numpy(validation_indices)
    fit_images = train_images[train_index_tensor]
    fit_labels = train_labels[train_index_tensor]
    validation_images = train_images[validation_index_tensor]
    validation_labels = train_labels[validation_index_tensor]

    torch.manual_seed(seed)
    supervised = USPSMatchedBackboneClassifier()
    optimizer = torch.optim.AdamW(
        supervised.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    generator = torch.Generator(device="cpu").manual_seed(seed)
    best_validation_accuracy = -1.0
    best_epoch = 0
    for epoch in range(1, epochs + 1):
        supervised.train()
        order = torch.randperm(fit_images.shape[0], generator=generator)
        loss_sum = 0.0
        processed = 0
        for start in range(0, order.shape[0], batch_size):
            indices = order[start : start + batch_size]
            logits = supervised(fit_images[indices])
            loss = F.cross_entropy(logits, fit_labels[indices])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            count = indices.numel()
            loss_sum += float(loss.detach()) * count
            processed += count
        validation_accuracy = _evaluate_accuracy(
            supervised, validation_images, validation_labels, batch_size
        )
        print(
            f"seed {seed} supervised epoch {epoch}/{epochs}: "
            f"train_loss={loss_sum / processed:.5f}, "
            f"validation_accuracy={validation_accuracy:.4%}"
        )
        if validation_accuracy > best_validation_accuracy:
            best_validation_accuracy = validation_accuracy
            best_epoch = epoch
            save_usps_checkpoint(
                supervised_checkpoint,
                supervised,
                {
                    "dataset": "USPS",
                    "architecture": supervised.ARCHITECTURE,
                    "seed": seed,
                    "split_seed": split_seed,
                    "train_examples": len(fit_labels),
                    "validation_examples": len(validation_labels),
                    "test_examples": len(test_labels),
                    "best_epoch": best_epoch,
                    "best_validation_accuracy": best_validation_accuracy,
                    "epochs_requested": epochs,
                    "batch_size": batch_size,
                    "optimizer": "AdamW",
                    "learning_rate": learning_rate,
                    "weight_decay": weight_decay,
                    "preprocessing": "native 16x16 grayscale, SVMlight [-1,1] mapped to [0,1], no augmentation",
                    "split_manifest": str(split_path.resolve()),
                },
            )
    supervised, supervised_metadata = load_usps_checkpoint(supervised_checkpoint)
    if (
        int(supervised_metadata.get("seed", -1)) != seed
        or int(supervised_metadata.get("split_seed", -1)) != split_seed
        or int(supervised_metadata.get("best_epoch", -1)) != best_epoch
    ):
        raise ValueError("reloaded USPS supervised checkpoint metadata mismatch")
    reloaded_validation_accuracy = _evaluate_accuracy(
        supervised, validation_images, validation_labels, batch_size
    )
    if not math.isclose(
        reloaded_validation_accuracy,
        best_validation_accuracy,
        rel_tol=0,
        abs_tol=1e-12,
    ):
        raise ValueError("reloaded USPS validation accuracy changed")
    supervised_train_features, _ = _extract_supervised(supervised, fit_images, batch_size)
    supervised_validation_features, _ = _extract_supervised(
        supervised, validation_images, batch_size
    )
    supervised_test_features, supervised_test_logits = _extract_supervised(
        supervised, test_images, batch_size
    )
    supervised_test_accuracy = float(
        (supervised_test_logits.argmax(dim=1) == test_labels).float().mean()
    )
    supervised_probe, supervised_mean, supervised_scale = _fit_probe(
        supervised_train_features,
        fit_labels,
        epochs=probe_epochs,
        batch_size=batch_size,
        seed=seed,
    )
    supervised_probe_validation_accuracy = _probe_accuracy(
        supervised_probe,
        supervised_mean,
        supervised_scale,
        supervised_validation_features,
        validation_labels,
        batch_size,
    )
    supervised_probe_test_accuracy = _probe_accuracy(
        supervised_probe,
        supervised_mean,
        supervised_scale,
        supervised_test_features,
        test_labels,
        batch_size,
    )
    supervised_representation_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        supervised_representation_path,
        dataset=np.asarray("USPS"),
        architecture=np.asarray(supervised.ARCHITECTURE),
        seed=np.asarray(seed, dtype=np.int64),
        split_seed=np.asarray(split_seed, dtype=np.int64),
        test_features=supervised_test_features.numpy(),
        test_logits=supervised_test_logits.numpy(),
        test_labels=test_labels.numpy(),
        metadata=np.asarray(
            json.dumps(
                {
                    "dataset": "USPS",
                    "architecture": supervised.ARCHITECTURE,
                    "seed": seed,
                    "split_seed": split_seed,
                    "best_epoch": best_epoch,
                    "checkpoint": str(supervised_checkpoint.resolve()),
                    "split_manifest": str(split_path.resolve()),
                },
                sort_keys=True,
            )
        ),
    )

    torch.manual_seed(seed)
    structural = MNISTStructuralEncoder(
        grid_size=USPSMatchedBackboneClassifier.GRID_SIZE, architecture="wide"
    )
    structural_loss = train_structural(
        structural,
        fit_images,
        epochs,
        batch_size,
        learning_rate,
        seed,
    )
    save_checkpoint(
        structural_checkpoint,
        structural,
        {
            "dataset": "USPS",
            "architecture": "MNISTStructuralEncoder-wide",
            "seed": seed,
            "split_seed": split_seed,
            "train_examples": len(fit_labels),
            "validation_examples": len(validation_labels),
            "test_examples": len(test_labels),
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "objective": "SingleSampleStructuralLoss",
            "checkpoint_policy": "fixed epoch schedule; no test-based selection",
            "preprocessing": "native 16x16 grayscale, SVMlight [-1,1] mapped to [0,1], no augmentation",
            "split_manifest": str(split_path.resolve()),
            "final_epoch_mean_structural_loss": structural_loss,
        },
    )
    structural, structural_metadata = load_checkpoint(structural_checkpoint)
    if (
        structural_metadata.get("dataset") != "USPS"
        or int(structural_metadata.get("seed", -1)) != seed
        or int(structural_metadata.get("split_seed", -1)) != split_seed
    ):
        raise ValueError("reloaded USPS structural checkpoint metadata mismatch")
    structural_train_features, _, _ = _extract_structural(
        structural, fit_images, batch_size
    )
    structural_validation_features, _, _ = _extract_structural(
        structural, validation_images, batch_size
    )
    structural_test_features, test_mass, test_orientation = _extract_structural(
        structural, test_images, batch_size
    )
    structural_probe, structural_mean, structural_scale = _fit_probe(
        structural_train_features,
        fit_labels,
        epochs=probe_epochs,
        batch_size=batch_size,
        seed=seed,
    )
    structural_probe_validation_accuracy = _probe_accuracy(
        structural_probe,
        structural_mean,
        structural_scale,
        structural_validation_features,
        validation_labels,
        batch_size,
    )
    structural_probe_test_accuracy = _probe_accuracy(
        structural_probe,
        structural_mean,
        structural_scale,
        structural_test_features,
        test_labels,
        batch_size,
    )
    target_mass, target_orientation, valid = image_structural_targets(
        test_images.numpy(), grid_size=USPSMatchedBackboneClassifier.GRID_SIZE
    )
    if not valid.all():
        raise ValueError("USPS test set contains an image without foreground energy")
    descriptors = structural_descriptors(target_mass, target_orientation)
    weighted_pair = np.concatenate(
        (
            descriptors.relative_difference
            * np.sqrt(descriptors.pair_weights),
            descriptors.cancellation * np.sqrt(descriptors.pair_weights),
        ),
        axis=1,
    )
    structural_probe_logits = structural_probe(
        (structural_test_features - structural_mean) / structural_scale
    ).detach().cpu().numpy()
    structural_class_accuracy = _accuracy_by_class(
        structural_probe_logits.argmax(axis=1), test_labels.numpy()
    )
    supervised_class_accuracy = _accuracy_by_class(
        supervised_test_logits.argmax(dim=1).numpy(), test_labels.numpy()
    )
    if set(structural_class_accuracy) != set(range(10)) or set(
        supervised_class_accuracy
    ) != set(range(10)):
        raise ValueError("USPS official test set must contain all ten classes")

    structural_representation_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        structural_representation_path,
        dataset=np.asarray("USPS"),
        architecture=np.asarray("wide"),
        seed=np.asarray(seed, dtype=np.int64),
        split_seed=np.asarray(split_seed, dtype=np.int64),
        test_features=structural_test_features.numpy(),
        test_probe_logits=structural_probe_logits,
        test_labels=test_labels.numpy(),
        test_target_mass=target_mass.astype(np.float32),
        test_target_orientation=target_orientation.astype(np.float32),
        test_predicted_mass=test_mass.numpy(),
        test_predicted_orientation=test_orientation.numpy(),
        test_probe_weight=structural_probe.weight.detach().cpu().numpy(),
        test_probe_bias=structural_probe.bias.detach().cpu().numpy(),
        test_probe_mean=structural_mean.numpy(),
        test_probe_scale=structural_scale.numpy(),
        metadata=np.asarray(
            json.dumps(
                {
                    "dataset": "USPS",
                    "architecture": "wide",
                    "seed": seed,
                    "split_seed": split_seed,
                    "checkpoint": str(structural_checkpoint.resolve()),
                    "split_manifest": str(split_path.resolve()),
                },
                sort_keys=True,
            )
        ),
    )
    row: dict[str, object] = {
        "dataset": "USPS",
        "architecture": "wide-32-64-64-linear-grid4",
        "split_seed": split_seed,
        "training_seed": seed,
        "train_examples": len(fit_labels),
        "validation_examples": len(validation_labels),
        "test_examples": len(test_labels),
        "epochs": epochs,
        "batch_size": batch_size,
        "probe_epochs": probe_epochs,
        "best_epoch": best_epoch,
        "best_validation_accuracy": f"{best_validation_accuracy:.8f}",
        "supervised_direct_test_accuracy": f"{supervised_test_accuracy:.8f}",
        "supervised_linear_probe_test_accuracy": (
            f"{supervised_probe_test_accuracy:.8f}"
        ),
        "structural_probe_macro_accuracy": (
            f"{np.mean(list(structural_class_accuracy.values())):.8f}"
        ),
        "supervised_classifier_macro_accuracy": (
            f"{np.mean(list(supervised_class_accuracy.values())):.8f}"
        ),
        "structural_loss_last_epoch": f"{structural_loss:.8f}",
        "structural_validation_probe_accuracy": (
            f"{structural_probe_validation_accuracy:.8f}"
        ),
        "structural_linear_probe_test_accuracy": (
            f"{structural_probe_test_accuracy:.8f}"
        ),
        "supervised_probe_delta_vs_structural_pp": (
            f"{(supervised_probe_test_accuracy - structural_probe_test_accuracy) * 100:.4f}"
        ),
        "structural_embedding_between_class_variance_ratio": (
            f"{between_class_variance_ratio(structural_test_features.numpy(), test_labels.numpy()):.6f}"
        ),
        "supervised_embedding_between_class_variance_ratio": (
            f"{between_class_variance_ratio(supervised_test_features.numpy(), test_labels.numpy()):.6f}"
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
        "linear_cka_between_test_embeddings": (
            f"{_linear_cka(structural_test_features.numpy(), supervised_test_features.numpy()):.6f}"
        ),
        "structural_checkpoint": str(structural_checkpoint.resolve()),
        "supervised_checkpoint": str(supervised_checkpoint.resolve()),
        "structural_representation_file": str(structural_representation_path.resolve()),
        "supervised_representation_file": str(supervised_representation_path.resolve()),
        "split_manifest": str(split_path.resolve()),
    }
    _append_result(results_path, row, overwrite=overwrite)
    print(
        f"USPS seed {seed}: direct={supervised_test_accuracy:.4%}; "
        f"supervised probe={supervised_probe_test_accuracy:.4%}; "
        f"structural probe={structural_probe_test_accuracy:.4%}; "
        f"delta={(supervised_probe_test_accuracy - structural_probe_test_accuracy) * 100:+.2f} pp"
    )
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--split-manifest", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINTS)
    parser.add_argument(
        "--representation-dir", type=Path, default=DEFAULT_REPRESENTATIONS
    )
    parser.add_argument("--results-csv", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--split-seed", type=int, default=17)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--probe-epochs", type=int, default=10)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    run_seed(
        seed=args.seed,
        split_seed=args.split_seed,
        dataset_root=args.dataset_root,
        split_path=args.split_manifest,
        checkpoint_dir=args.checkpoint_dir,
        representation_dir=args.representation_dir,
        results_path=args.results_csv,
        epochs=args.epochs,
        batch_size=args.batch_size,
        probe_epochs=args.probe_epochs,
        validation_fraction=args.validation_fraction,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        threads=args.threads,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
