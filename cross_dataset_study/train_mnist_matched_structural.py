"""Train the MNIST structural encoder on the supervised run's exact split."""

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

from structural_learning.model import (
    MNISTStructuralEncoder,
    load_checkpoint,
    save_checkpoint,
)
from structural_learning.train_mnist import load_local_mnist, train_structural

from .analysis import image_structural_targets
from .supervised_models import load_mnist_checkpoint
from .train_mnist_supervised import evaluate_accuracy


ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = Path.home() / ".keras" / "datasets" / "mnist.npz"
DEFAULT_SUPERVISED_CHECKPOINT = (
    ROOT / "checkpoints" / "supervised" / "mnist" / "seed_17.pt"
)
DEFAULT_STRUCTURAL_CHECKPOINT = (
    ROOT / "checkpoints" / "structural" / "mnist" / "seed_17.pt"
)
DEFAULT_SPLIT = ROOT / "splits" / "mnist_seed17.csv"
DEFAULT_REPRESENTATIONS = ROOT / "representations" / "mnist_seed17_matched.npz"
DEFAULT_RESULTS = ROOT / "results" / "mnist_matched_comparison.csv"
RESULT_FIELDS = (
    "dataset",
    "split_seed",
    "training_seed",
    "train_examples",
    "validation_examples",
    "test_examples",
    "epochs",
    "batch_size",
    "structural_loss_last_epoch",
    "supervised_validation_accuracy",
    "supervised_test_accuracy",
    "supervised_embedding_probe_validation_accuracy",
    "supervised_embedding_probe_test_accuracy",
    "random_structural_probe_validation_accuracy",
    "random_structural_probe_test_accuracy",
    "trained_structural_probe_validation_accuracy",
    "trained_structural_probe_test_accuracy",
    "structural_training_seconds",
    "supervised_checkpoint",
    "structural_checkpoint",
    "representation_file",
)


def load_mnist_split(
    manifest_path: Path, train_labels: np.ndarray
) -> tuple[np.ndarray, np.ndarray, int]:
    with manifest_path.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    if len(rows) != train_labels.size:
        raise ValueError("MNIST split manifest row count does not match the dataset")
    row_indices = np.asarray([int(row["row_index"]) for row in rows], dtype=np.int64)
    if not np.array_equal(np.sort(row_indices), np.arange(train_labels.size)):
        raise ValueError("MNIST split manifest must cover every training row once")
    if any(
        int(row["label"]) != int(train_labels[int(row["row_index"])])
        for row in rows
    ):
        raise ValueError("MNIST split manifest labels do not match the local archive")
    split_seeds = {int(row["seed"]) for row in rows}
    if len(split_seeds) != 1:
        raise ValueError("MNIST split manifest contains multiple split seeds")
    train_indices = np.asarray(
        [int(row["row_index"]) for row in rows if row["split"] == "train"],
        dtype=np.int64,
    )
    validation_indices = np.asarray(
        [int(row["row_index"]) for row in rows if row["split"] == "validation"],
        dtype=np.int64,
    )
    if train_indices.size != 55000 or validation_indices.size != 5000:
        raise ValueError("matched MNIST comparison requires a 55k/5k train/validation split")
    return train_indices, validation_indices, split_seeds.pop()


@torch.no_grad()
def _extract_supervised(
    model: nn.Module, images: Tensor, batch_size: int
) -> tuple[Tensor, Tensor]:
    embeddings, logits = [], []
    model.eval()
    for start in range(0, images.shape[0], batch_size):
        batch = images[start : start + batch_size]
        features = model.forward_features(batch)
        embeddings.append(features)
        logits.append(model.classify_features(features))
    return torch.cat(embeddings), torch.cat(logits)


@torch.no_grad()
def _extract_structural(
    model: MNISTStructuralEncoder, images: Tensor, batch_size: int
) -> tuple[Tensor, Tensor, Tensor]:
    embeddings, masses, orientations = [], [], []
    model.eval()
    for start in range(0, images.shape[0], batch_size):
        energy_logits, orientation_logits, features = model(
            images[start : start + batch_size]
        )
        embeddings.append(features.flatten(start_dim=1))
        masses.append(F.softmax(energy_logits, dim=-1))
        orientations.append(torch.tanh(orientation_logits))
    return torch.cat(embeddings), torch.cat(masses), torch.cat(orientations)


def _image_targets(images: Tensor) -> tuple[np.ndarray, np.ndarray]:
    mass, orientation, valid = image_structural_targets(
        images.numpy(), grid_size=7
    )
    if not valid.all():
        raise ValueError("MNIST contains an image without foreground energy")
    return mass.astype(np.float32), orientation.astype(np.float32)


def _fit_probe(
    train_features: Tensor,
    train_labels: Tensor,
    *,
    epochs: int,
    batch_size: int,
    seed: int,
) -> tuple[nn.Linear, Tensor, Tensor]:
    torch.manual_seed(seed)
    mean = train_features.mean(dim=0, keepdim=True)
    scale = train_features.std(dim=0, keepdim=True, unbiased=False).clamp_min(1e-6)
    features = (train_features - mean) / scale
    probe = nn.Linear(features.shape[1], int(train_labels.max().item()) + 1)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=1e-3, weight_decay=1e-4)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    probe.train()
    for _ in range(epochs):
        order = torch.randperm(features.shape[0], generator=generator)
        for start in range(0, order.shape[0], batch_size):
            indices = order[start : start + batch_size]
            loss = F.cross_entropy(probe(features[indices]), train_labels[indices])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return probe.eval(), mean, scale


@torch.no_grad()
def _probe_accuracy(
    probe: nn.Linear,
    mean: Tensor,
    scale: Tensor,
    features: Tensor,
    labels: Tensor,
    batch_size: int,
) -> float:
    correct = 0
    for start in range(0, features.shape[0], batch_size):
        batch = (features[start : start + batch_size] - mean) / scale
        targets = labels[start : start + batch_size]
        correct += int((probe(batch).argmax(dim=1) == targets).sum().item())
    return correct / labels.shape[0]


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


def _validate_results_path(path: Path) -> None:
    if path.exists() and path.stat().st_size:
        with path.open(newline="", encoding="utf-8") as source:
            fields = tuple(next(csv.reader(source), []))
        if fields != RESULT_FIELDS:
            raise ValueError(f"result CSV has an incompatible header: {path}")


def train_matched_structural(
    *,
    dataset_path: Path = DEFAULT_DATASET,
    supervised_checkpoint: Path = DEFAULT_SUPERVISED_CHECKPOINT,
    structural_checkpoint: Path = DEFAULT_STRUCTURAL_CHECKPOINT,
    split_path: Path = DEFAULT_SPLIT,
    representation_path: Path = DEFAULT_REPRESENTATIONS,
    results_path: Path = DEFAULT_RESULTS,
    epochs: int = 5,
    batch_size: int = 256,
    probe_epochs: int = 10,
    probe_batch_size: int = 256,
    learning_rate: float = 1e-3,
    seed: int = 17,
    threads: int = 4,
    overwrite: bool = False,
) -> dict[str, float | int | str]:
    if (
        epochs < 1
        or batch_size < 1
        or probe_epochs < 1
        or probe_batch_size < 1
        or threads < 1
    ):
        raise ValueError("epochs, batch sizes, and threads must be positive")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be positive and finite")
    dataset_path = dataset_path.expanduser()
    supervised_checkpoint = supervised_checkpoint.expanduser()
    structural_checkpoint = structural_checkpoint.expanduser()
    split_path = split_path.expanduser()
    representation_path = representation_path.expanduser()
    results_path = results_path.expanduser()
    _validate_results_path(results_path)
    if structural_checkpoint.exists() and not overwrite:
        raise FileExistsError(
            f"structural checkpoint already exists: {structural_checkpoint}"
        )
    if representation_path.exists() and not overwrite:
        raise FileExistsError(f"representation file already exists: {representation_path}")
    if not supervised_checkpoint.is_file():
        raise FileNotFoundError(
            f"supervised MNIST checkpoint not found: {supervised_checkpoint}"
        )

    torch.set_num_threads(threads)
    train_images, train_labels, test_images, test_labels = load_local_mnist(dataset_path)
    train_indices, validation_indices, split_seed = load_mnist_split(
        split_path, train_labels.numpy()
    )
    supervised_model, supervised_metadata = load_mnist_checkpoint(supervised_checkpoint)
    if (
        supervised_metadata.get("dataset") != "MNIST"
        or int(supervised_metadata.get("seed", -1)) != seed
        or int(supervised_metadata.get("split_seed", -1)) != split_seed
        or int(supervised_metadata.get("train_examples", -1)) != len(train_indices)
        or int(supervised_metadata.get("validation_examples", -1))
        != len(validation_indices)
    ):
        raise ValueError("supervised checkpoint does not match the MNIST split manifest")

    train_index_tensor = torch.from_numpy(train_indices)
    validation_index_tensor = torch.from_numpy(validation_indices)
    fit_images = train_images[train_index_tensor]
    fit_labels = train_labels[train_index_tensor]
    validation_images = train_images[validation_index_tensor]
    validation_labels = train_labels[validation_index_tensor]
    test_indices = np.arange(test_labels.shape[0], dtype=np.int64)

    torch.manual_seed(seed)
    structural_model = MNISTStructuralEncoder(architecture="compact")
    random_model = MNISTStructuralEncoder(architecture="compact")
    random_model.load_state_dict(structural_model.state_dict())
    started = time.monotonic()
    structural_loss = train_structural(
        structural_model,
        fit_images,
        epochs,
        batch_size,
        learning_rate,
        seed,
    )
    training_seconds = time.monotonic() - started
    save_checkpoint(
        structural_checkpoint,
        structural_model,
        {
            "dataset": "MNIST",
            "architecture": "MNISTStructuralEncoder-compact",
            "seed": seed,
            "split_seed": split_seed,
            "train_examples": int(fit_images.shape[0]),
            "validation_examples": int(validation_images.shape[0]),
            "test_examples": int(test_images.shape[0]),
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "objective": "SingleSampleStructuralLoss",
            "checkpoint_policy": "fixed epoch schedule; no test-based selection",
            "split_manifest": str(split_path.expanduser().resolve()),
            "final_epoch_mean_structural_loss": structural_loss,
        },
    )
    structural_model, structural_metadata = load_checkpoint(structural_checkpoint)
    if (
        structural_metadata.get("dataset") != "MNIST"
        or int(structural_metadata.get("split_seed", -1)) != split_seed
    ):
        raise ValueError("reloaded structural checkpoint metadata mismatch")

    supervised_train, supervised_train_logits = _extract_supervised(
        supervised_model, fit_images, probe_batch_size
    )
    supervised_validation, supervised_validation_logits = _extract_supervised(
        supervised_model, validation_images, probe_batch_size
    )
    supervised_test, supervised_test_logits = _extract_supervised(
        supervised_model, test_images, probe_batch_size
    )
    random_validation, _, _ = _extract_structural(
        random_model, validation_images, probe_batch_size
    )
    random_test, _, _ = _extract_structural(random_model, test_images, probe_batch_size)
    structural_train, _, _ = _extract_structural(
        structural_model, fit_images, probe_batch_size
    )
    structural_validation, validation_mass, validation_orientation = (
        _extract_structural(structural_model, validation_images, probe_batch_size)
    )
    structural_test, test_mass, test_orientation = _extract_structural(
        structural_model, test_images, probe_batch_size
    )

    supervised_validation_accuracy = evaluate_accuracy(
        supervised_model, validation_images, validation_labels, probe_batch_size
    )
    supervised_test_accuracy = evaluate_accuracy(
        supervised_model, test_images, test_labels, probe_batch_size
    )
    probe_results = {}
    probe_states: dict[str, np.ndarray] = {}

    def run_probe(
        name: str,
        train_features: Tensor,
        validation_features: Tensor,
        test_features: Tensor,
    ) -> None:
        probe, mean, scale = _fit_probe(
            train_features,
            fit_labels,
            epochs=probe_epochs,
            batch_size=probe_batch_size,
            seed=seed,
        )
        probe_results[name] = (
            _probe_accuracy(
                probe, mean, scale, validation_features, validation_labels, probe_batch_size
            ),
            _probe_accuracy(
                probe, mean, scale, test_features, test_labels, probe_batch_size
            ),
        )
        probe_states[f"{name}_probe_weight"] = probe.weight.detach().cpu().numpy()
        probe_states[f"{name}_probe_bias"] = probe.bias.detach().cpu().numpy()
        probe_states[f"{name}_probe_mean"] = mean.cpu().numpy()
        probe_states[f"{name}_probe_scale"] = scale.cpu().numpy()

    run_probe(
        "supervised_embedding",
        supervised_train,
        supervised_validation,
        supervised_test,
    )
    del supervised_train
    random_train, _, _ = _extract_structural(random_model, fit_images, probe_batch_size)
    run_probe(
        "random_structural",
        random_train,
        random_validation,
        random_test,
    )
    del random_train
    run_probe(
        "trained_structural",
        structural_train,
        structural_validation,
        structural_test,
    )
    del structural_train

    validation_target_mass, validation_target_orientation = _image_targets(
        validation_images
    )
    test_target_mass, test_target_orientation = _image_targets(test_images)
    representation_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        representation_path,
        dataset=np.asarray("MNIST"),
        split_seed=np.asarray(split_seed, dtype=np.int64),
        training_seed=np.asarray(seed, dtype=np.int64),
        train_indices=train_indices,
        validation_indices=validation_indices,
        test_indices=test_indices,
        train_labels=fit_labels.numpy(),
        validation_labels=validation_labels.numpy(),
        test_labels=test_labels.numpy(),
        supervised_validation_embeddings=supervised_validation.numpy(),
        supervised_test_embeddings=supervised_test.numpy(),
        supervised_validation_logits=supervised_validation_logits.numpy(),
        supervised_test_logits=supervised_test_logits.numpy(),
        random_structural_validation_embeddings=random_validation.numpy(),
        random_structural_test_embeddings=random_test.numpy(),
        structural_validation_embeddings=structural_validation.numpy(),
        structural_test_embeddings=structural_test.numpy(),
        structural_validation_predicted_mass=validation_mass.numpy(),
        structural_test_predicted_mass=test_mass.numpy(),
        structural_validation_predicted_orientation=validation_orientation.numpy(),
        structural_test_predicted_orientation=test_orientation.numpy(),
        validation_target_mass=validation_target_mass,
        validation_target_orientation=validation_target_orientation,
        test_target_mass=test_target_mass,
        test_target_orientation=test_target_orientation,
        **probe_states,
    )

    result: dict[str, object] = {
        "dataset": "MNIST",
        "split_seed": split_seed,
        "training_seed": seed,
        "train_examples": len(fit_labels),
        "validation_examples": len(validation_labels),
        "test_examples": len(test_labels),
        "epochs": epochs,
        "batch_size": batch_size,
        "structural_loss_last_epoch": f"{structural_loss:.8f}",
        "supervised_validation_accuracy": f"{supervised_validation_accuracy:.8f}",
        "supervised_test_accuracy": f"{supervised_test_accuracy:.8f}",
        "supervised_embedding_probe_validation_accuracy": (
            f"{probe_results['supervised_embedding'][0]:.8f}"
        ),
        "supervised_embedding_probe_test_accuracy": (
            f"{probe_results['supervised_embedding'][1]:.8f}"
        ),
        "random_structural_probe_validation_accuracy": (
            f"{probe_results['random_structural'][0]:.8f}"
        ),
        "random_structural_probe_test_accuracy": (
            f"{probe_results['random_structural'][1]:.8f}"
        ),
        "trained_structural_probe_validation_accuracy": (
            f"{probe_results['trained_structural'][0]:.8f}"
        ),
        "trained_structural_probe_test_accuracy": (
            f"{probe_results['trained_structural'][1]:.8f}"
        ),
        "structural_training_seconds": f"{training_seconds:.2f}",
        "supervised_checkpoint": str(supervised_checkpoint.expanduser().resolve()),
        "structural_checkpoint": str(structural_checkpoint.expanduser().resolve()),
        "representation_file": str(representation_path.expanduser().resolve()),
    }
    _append_result(results_path, result, overwrite=overwrite)
    print(
        f"matched MNIST: supervised test={supervised_test_accuracy:.4%}; "
        f"random structural probe test="
        f"{probe_results['random_structural'][1]:.4%}; trained structural probe "
        f"test={probe_results['trained_structural'][1]:.4%}; "
        f"representations={representation_path}"
    )
    return {
        "supervised_test_accuracy": supervised_test_accuracy,
        "random_structural_probe_test_accuracy": probe_results["random_structural"][1],
        "trained_structural_probe_test_accuracy": probe_results["trained_structural"][1],
        "structural_loss_last_epoch": structural_loss,
        "structural_training_seconds": training_seconds,
        "representation_file": str(representation_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument(
        "--supervised-checkpoint",
        type=Path,
        default=DEFAULT_SUPERVISED_CHECKPOINT,
    )
    parser.add_argument(
        "--structural-checkpoint",
        type=Path,
        default=DEFAULT_STRUCTURAL_CHECKPOINT,
    )
    parser.add_argument("--split-manifest", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--representations", type=Path, default=DEFAULT_REPRESENTATIONS)
    parser.add_argument("--results-csv", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--probe-epochs", type=int, default=10)
    parser.add_argument("--probe-batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    train_matched_structural(
        dataset_path=args.dataset,
        supervised_checkpoint=args.supervised_checkpoint,
        structural_checkpoint=args.structural_checkpoint,
        split_path=args.split_manifest,
        representation_path=args.representations,
        results_path=args.results_csv,
        epochs=args.epochs,
        batch_size=args.batch_size,
        probe_epochs=args.probe_epochs,
        probe_batch_size=args.probe_batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
        threads=args.threads,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
