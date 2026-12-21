"""Compare MNIST structural training across batch-size and epoch settings."""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import pickle
import tarfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from .train_mnist import (
    DEFAULT_DATASET,
    MNISTStructuralEncoder,
    extract_features,
    load_local_mnist,
    train_linear_probe,
    train_structural,
)
from .model import save_checkpoint

CIFAR10_PYTHON_MD5 = "c58f30108f718f92721af3b95e74349a"

LEGACY_FIELDS = (
    "run_id",
    "timestamp_utc",
    "dataset",
    "unsupervised_train_images",
    "probe_train_images",
    "test_images",
    "batch_size",
    "epochs",
    "optimizer_steps",
    "mean_structural_loss",
    "baseline_test_accuracy",
    "trained_test_accuracy",
    "accuracy_delta_percentage_points",
    "structural_training_seconds",
    "total_trial_seconds",
    "probe_epochs",
    "seed",
)
FIELDS = LEGACY_FIELDS[:3] + ("preprocessing",) + LEGACY_FIELDS[3:]
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[256, 1024])
    parser.add_argument("--epoch-counts", nargs="+", type=int, default=[1, 3, 5])
    parser.add_argument("--probe-epochs", type=int, default=5)
    parser.add_argument("--probe-batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--train-limit", type=int, default=None)
    parser.add_argument(
        "--cifar-rgb-native",
        action="store_true",
        help="use native 32x32 RGB CIFAR-10 inputs with luminance-derived targets",
    )
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument(
        "--architecture",
        choices=tuple(MNISTStructuralEncoder.ARCHITECTURES),
        default="compact",
    )
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument(
        "--results-csv",
        type=Path,
        default=None,
    )
    args = parser.parse_args()
    if any(size < 1 for size in args.batch_sizes):
        parser.error("all batch sizes must be positive")
    if any(epochs < 1 for epochs in args.epoch_counts):
        parser.error("all epoch counts must be positive")
    if args.probe_epochs < 1 or args.probe_batch_size < 1 or args.threads < 1:
        parser.error("probe settings and threads must be positive")
    if args.train_limit is not None and args.train_limit < 2:
        parser.error("train-limit must be at least 2")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("learning-rate must be a positive finite number")
    if args.results_csv is None:
        default_filename = (
            "rgb_cifar10_batch_epoch_results.csv"
            if args.cifar_rgb_native
            else "mnist_batch_epoch_results.csv"
        )
        args.results_csv = PROJECT_ROOT / "results" / default_filename
    return args


def validate_results_file(path: Path) -> tuple[str, ...]:
    if not path.exists() or path.stat().st_size == 0:
        return FIELDS
    with path.open(newline="", encoding="utf-8") as results:
        existing_fields = tuple(next(csv.reader(results), []))
    if existing_fields not in (FIELDS, LEGACY_FIELDS):
        raise ValueError(
            f"results file has an incompatible header; choose another path: {path}"
        )
    return existing_fields


def append_result(
    path: Path, row: dict[str, object], fields: tuple[str, ...]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as results:
        writer = csv.DictWriter(results, fieldnames=fields)
        if write_header:
            writer.writeheader()
        writer.writerow({name: row[name] for name in fields})
        results.flush()


def _read_cifar_batch(
    archive: tarfile.TarFile, name: str
) -> tuple[np.ndarray, np.ndarray]:
    member = archive.extractfile(name)
    if member is None:
        raise ValueError(f"CIFAR archive is missing {name}")
    with member:
        batch = pickle.load(member, encoding="bytes")
    data = np.asarray(batch[b"data"], dtype=np.uint8)
    labels = np.asarray(batch[b"labels"], dtype=np.int64)
    if data.shape != (10000, 3072) or labels.shape != (10000,):
        raise ValueError(f"CIFAR batch has unexpected shapes: {name}")
    return data, labels


def _convert_cifar_images(data: np.ndarray) -> np.ndarray:
    rgb = data.reshape(-1, 3, 32, 32)
    grayscale_28 = np.empty((rgb.shape[0], 28, 28), dtype=np.uint8)
    for start in range(0, rgb.shape[0], 1024):
        pixels = torch.from_numpy(rgb[start : start + 1024].copy()).float().div_(255)
        luminance = (
            0.299 * pixels[:, 0:1]
            + 0.587 * pixels[:, 1:2]
            + 0.114 * pixels[:, 2:3]
        )
        resized = F.interpolate(
            luminance,
            size=(28, 28),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )
        grayscale_28[start : start + pixels.shape[0]] = (
            resized[:, 0].clamp_(0, 1).mul_(255).round().to(torch.uint8).numpy()
        )
    return grayscale_28


def _convert_cifar_rgb_native(data: np.ndarray) -> np.ndarray:
    rgb = np.asarray(data, dtype=np.uint8).reshape(-1, 3, 32, 32)
    return rgb


def load_experiment_dataset(
    path: Path, cifar_rgb_native: bool = False
) -> tuple[Tensor, Tensor, Tensor, Tensor, str]:
    if path.suffix == ".npz":
        if cifar_rgb_native:
            raise ValueError(
                "--cifar-rgb-native can only be used with a CIFAR-10 archive"
            )
        train_images, train_labels, test_images, test_labels = load_local_mnist(path)
        return (
            train_images,
            train_labels,
            test_images,
            test_labels,
            "native 28x28 grayscale",
        )
    if not path.name.endswith(".tar.gz"):
        raise ValueError("dataset must be a compatible .npz or CIFAR-10 .tar.gz archive")

    with path.open("rb") as archive_file:
        actual_md5 = hashlib.file_digest(archive_file, "md5").hexdigest()
    if actual_md5 != CIFAR10_PYTHON_MD5:
        raise ValueError(
            f"CIFAR-10 archive checksum mismatch: expected {CIFAR10_PYTHON_MD5}, "
            f"got {actual_md5}"
        )

    try:
        with tarfile.open(path, "r:gz") as archive:
            names = set(archive.getnames())
            batch_names = [
                f"cifar-10-batches-py/data_batch_{index}" for index in range(1, 6)
            ]
            test_name = "cifar-10-batches-py/test_batch"
            missing = set(batch_names + [test_name]) - names
            if missing:
                raise ValueError(f"CIFAR archive is missing members: {sorted(missing)}")
            train_label_array = np.empty((50000,), dtype=np.int64)
            if cifar_rgb_native:
                train_pixels = np.empty((50000, 3, 32, 32), dtype=np.uint8)
            else:
                train_pixels = np.empty((50000, 28, 28), dtype=np.uint8)
            offset = 0
            for name in batch_names:
                data, targets = _read_cifar_batch(archive, name)
                end = offset + targets.shape[0]
                if cifar_rgb_native:
                    train_pixels[offset:end] = _convert_cifar_rgb_native(data)
                else:
                    train_pixels[offset:end] = _convert_cifar_images(data)
                train_label_array[offset:end] = targets
                offset = end
            test_data, test_targets = _read_cifar_batch(archive, test_name)
            if cifar_rgb_native:
                test_pixels = _convert_cifar_rgb_native(test_data)
            else:
                test_pixels = _convert_cifar_images(test_data)
    except (EOFError, tarfile.TarError) as error:
        raise ValueError(f"unable to read complete CIFAR-10 archive: {error}") from error

    train_images = torch.from_numpy(train_pixels).float().div_(255)
    test_images = torch.from_numpy(test_pixels).float().div_(255)
    if not cifar_rgb_native:
        train_images = train_images.unsqueeze(1)
        test_images = test_images.unsqueeze(1)
    train_labels = torch.from_numpy(train_label_array)
    test_labels = torch.from_numpy(test_targets)
    return (
        train_images,
        train_labels,
        test_images,
        test_labels,
        (
            "native RGB 32x32 encoder input; luminance-derived structural targets"
            if cifar_rgb_native
            else "RGB luminance to grayscale; antialiased bilinear resize 32x32 to 28x28"
        ),
    )


def _make_encoder(
    images: Tensor, architecture: str = "compact"
) -> tuple[MNISTStructuralEncoder, int]:
    if images.ndim != 4 or images.shape[1] not in (1, 3):
        raise ValueError("experiment images must have one or three channels")
    height, width = images.shape[-2:]
    if height != width or height % 4:
        raise ValueError(
            "experiment images must be square with dimensions divisible by 4"
        )
    grid_size = height // 4
    return (
        MNISTStructuralEncoder(images.shape[1], grid_size, architecture),
        grid_size,
    )


def main() -> None:
    args = parse_args()
    args.dataset = args.dataset.expanduser().resolve()
    args.results_csv = args.results_csv.expanduser().resolve()
    result_fields = validate_results_file(args.results_csv)
    torch.set_num_threads(args.threads)

    (
        train_images,
        train_labels,
        test_images,
        test_labels,
        preprocessing,
    ) = load_experiment_dataset(args.dataset, args.cifar_rgb_native)
    structural_images = train_images
    if args.train_limit is not None:
        subset_generator = torch.Generator(device="cpu").manual_seed(args.seed)
        subset = torch.randperm(
            train_images.shape[0], generator=subset_generator
        )[: min(args.train_limit, train_images.shape[0])]
        structural_images = train_images[subset]

    torch.manual_seed(args.seed)
    baseline, grid_size = _make_encoder(train_images, args.architecture)
    baseline_train_features = extract_features(
        baseline, train_images, args.probe_batch_size
    )
    baseline_test_features = extract_features(
        baseline, test_images, args.probe_batch_size
    )
    baseline_accuracy = train_linear_probe(
        baseline_train_features,
        train_labels,
        baseline_test_features,
        test_labels,
        args.probe_epochs,
        args.probe_batch_size,
        args.seed,
    )
    del baseline_train_features, baseline_test_features

    run_id = str(uuid.uuid4())
    combinations = [
        (batch_size, epochs)
        for batch_size in args.batch_sizes
        for epochs in args.epoch_counts
    ]
    print(f"Dataset: {args.dataset}")
    print(f"Preprocessing: {preprocessing}")
    print(
        f"Image shape: {tuple(train_images.shape[1:])}; "
        f"structural grid: {grid_size}x{grid_size}"
    )
    print(
        f"Structural samples: {structural_images.shape[0]}; "
        f"probe train/test: {train_images.shape[0]}/{test_images.shape[0]}"
    )
    print(f"Random-feature baseline accuracy: {baseline_accuracy:.4%}")
    print(f"Recording each completed run in: {args.results_csv}")

    for batch_size, epochs in combinations:
        torch.manual_seed(args.seed)
        model, _ = _make_encoder(train_images, args.architecture)
        trial_started = time.monotonic()
        training_started = time.monotonic()
        mean_loss = train_structural(
            model,
            structural_images,
            epochs,
            batch_size,
            args.learning_rate,
            args.seed,
        )
        checkpoint_path = None
        if args.checkpoint_dir is not None:
            checkpoint_path = (
                args.checkpoint_dir.expanduser()
                / Path(args.dataset).stem
                / args.architecture
                / f"seed_{args.seed}_batch_{batch_size}_epochs_{epochs}.pt"
            )
            save_checkpoint(
                checkpoint_path,
                model,
                {
                    "dataset": str(args.dataset),
                    "seed": args.seed,
                    "epochs": epochs,
                    "batch_size": batch_size,
                    "learning_rate": args.learning_rate,
                    "objective": "SingleSampleStructuralLoss",
                },
            )
        training_seconds = time.monotonic() - training_started

        train_features = extract_features(
            model, train_images, args.probe_batch_size
        )
        test_features = extract_features(
            model, test_images, args.probe_batch_size
        )
        trained_accuracy = train_linear_probe(
            train_features,
            train_labels,
            test_features,
            test_labels,
            args.probe_epochs,
            args.probe_batch_size,
            args.seed,
        )
        del train_features, test_features
        total_seconds = time.monotonic() - trial_started
        optimizer_steps = epochs * math.ceil(
            structural_images.shape[0] / batch_size
        )
        row: dict[str, object] = {
            "run_id": run_id,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "dataset": str(args.dataset),
            "preprocessing": preprocessing,
            "unsupervised_train_images": structural_images.shape[0],
            "probe_train_images": train_images.shape[0],
            "test_images": test_images.shape[0],
            "batch_size": batch_size,
            "epochs": epochs,
            "optimizer_steps": optimizer_steps,
            "mean_structural_loss": f"{mean_loss:.8f}",
            "baseline_test_accuracy": f"{baseline_accuracy:.8f}",
            "trained_test_accuracy": f"{trained_accuracy:.8f}",
            "accuracy_delta_percentage_points": (
                f"{(trained_accuracy - baseline_accuracy) * 100:.4f}"
            ),
            "structural_training_seconds": f"{training_seconds:.2f}",
            "total_trial_seconds": f"{total_seconds:.2f}",
            "probe_epochs": args.probe_epochs,
            "seed": args.seed,
        }
        append_result(args.results_csv, row, result_fields)
        print(
            f"batch={batch_size}, epochs={epochs}: "
            f"loss={mean_loss:.6f}, test={trained_accuracy:.4%}, "
            f"delta={(trained_accuracy - baseline_accuracy) * 100:+.2f} pp, "
            f"train={training_seconds:.1f}s"
            + (f", checkpoint={checkpoint_path}" if checkpoint_path else "")
        )


if __name__ == "__main__":
    main()
