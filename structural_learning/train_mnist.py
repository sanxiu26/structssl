"""Train the structural objective on local MNIST and evaluate frozen features.

The structural training loop uses images only, one image per optimizer step.
Labels are used afterward to train linear probes on frozen representations;
test labels are used only for the final accuracy report.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .loss import SingleSampleStructuralLoss
from .model import MNISTStructuralEncoder, save_checkpoint


DEFAULT_DATASET = Path.home() / ".keras" / "datasets" / "mnist.npz"


def load_local_mnist(path: Path) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    if not path.is_file():
        raise FileNotFoundError(f"Local MNIST archive not found: {path}")
    with np.load(path) as dataset:
        required = {"x_train", "y_train", "x_test", "y_test"}
        missing = required.difference(dataset.files)
        if missing:
            raise ValueError(f"MNIST archive is missing arrays: {sorted(missing)}")
        x_train = dataset["x_train"]
        y_train = dataset["y_train"]
        x_test = dataset["x_test"]
        y_test = dataset["y_test"]

    if x_train.ndim != 3 or x_train.shape[1:] != (28, 28):
        raise ValueError("x_train must have shape [N, 28, 28]")
    if x_test.ndim != 3 or x_test.shape[1:] != (28, 28):
        raise ValueError("x_test must have shape [N, 28, 28]")
    if y_train.shape != (x_train.shape[0],) or y_test.shape != (x_test.shape[0],):
        raise ValueError("MNIST image and label counts do not match")
    if not np.isfinite(x_train).all() or not np.isfinite(x_test).all():
        raise ValueError("MNIST images must contain only finite pixel values")
    if x_train.min() < 0 or x_train.max() > 255 or x_test.min() < 0 or x_test.max() > 255:
        raise ValueError("MNIST pixel values must be in [0, 255]")
    if y_train.min() < 0 or y_train.max() > 9 or y_test.min() < 0 or y_test.max() > 9:
        raise ValueError("MNIST labels must be integers in [0, 9]")

    train_images = torch.from_numpy(x_train.astype(np.float32) / 255.0).unsqueeze(1)
    test_images = torch.from_numpy(x_test.astype(np.float32) / 255.0).unsqueeze(1)
    train_labels = torch.from_numpy(y_train.astype(np.int64))
    test_labels = torch.from_numpy(y_test.astype(np.int64))
    return train_images, train_labels, test_images, test_labels


def train_structural(
    model: MNISTStructuralEncoder,
    images: Tensor,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
) -> float:
    objective = SingleSampleStructuralLoss(grid_size=model.grid_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    last_epoch_mean_loss = math.nan

    model.train()
    for epoch in range(epochs):
        order = torch.randperm(images.shape[0], generator=generator)
        loss_sum = 0.0
        processed = 0
        next_report = 10000
        for start in range(0, images.shape[0], batch_size):
            indices = order[start : start + batch_size]
            batch_images = images[indices]
            energy_logits, orientation_logits, _ = model(batch_images)
            loss = objective(batch_images, energy_logits, orientation_logits)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            batch_count = batch_images.shape[0]
            loss_sum += loss.detach().item() * batch_count
            processed += batch_count

            if processed >= next_report or processed == images.shape[0]:
                print(
                    f"epoch {epoch + 1}: {processed}/{images.shape[0]} images "
                    f"(batch size {batch_size})"
                )
                next_report += 10000

        last_epoch_mean_loss = loss_sum / processed
        print(f"epoch {epoch + 1}: mean structural loss={last_epoch_mean_loss:.6f}")

    return last_epoch_mean_loss


@torch.no_grad()
def extract_features(model: MNISTStructuralEncoder, images: Tensor, batch_size: int) -> Tensor:
    model.eval()
    batches = []
    for start in range(0, images.shape[0], batch_size):
        _, _, features = model(images[start : start + batch_size])
        batches.append(features.flatten(start_dim=1))
    return torch.cat(batches)


def train_linear_probe(
    train_features: Tensor,
    train_labels: Tensor,
    test_features: Tensor,
    test_labels: Tensor,
    epochs: int,
    batch_size: int,
    seed: int,
) -> float:
    torch.manual_seed(seed)
    mean = train_features.mean(dim=0, keepdim=True)
    scale = train_features.std(dim=0, keepdim=True, unbiased=False).clamp_min(1e-6)
    train_features = (train_features - mean) / scale
    test_features = (test_features - mean) / scale

    class_count = int(train_labels.max().item()) + 1
    if test_labels.min().item() < 0 or test_labels.max().item() >= class_count:
        raise ValueError("test labels must be represented in the probe training labels")
    probe = nn.Linear(train_features.shape[1], class_count)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=1e-3, weight_decay=1e-4)
    generator = torch.Generator(device="cpu").manual_seed(seed)

    probe.train()
    for _ in range(epochs):
        order = torch.randperm(train_features.shape[0], generator=generator)
        for start in range(0, order.shape[0], batch_size):
            indices = order[start : start + batch_size]
            logits = probe(train_features[indices])
            loss = F.cross_entropy(logits, train_labels[indices])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

    probe.eval()
    with torch.no_grad():
        accuracy = (probe(test_features).argmax(dim=1) == test_labels).float().mean()
    return accuracy.item()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--structural-batch-size", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--probe-epochs", type=int, default=5)
    parser.add_argument("--probe-batch-size", type=int, default=256)
    parser.add_argument("--train-limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument(
        "--architecture", choices=tuple(MNISTStructuralEncoder.ARCHITECTURES),
        default="compact",
    )
    parser.add_argument("--save-checkpoint", type=Path, default=None)
    args = parser.parse_args()
    if args.epochs < 1 or args.probe_epochs < 1 or args.threads < 1:
        parser.error("epochs, probe-epochs, and threads must be positive")
    if args.structural_batch_size < 1:
        parser.error("structural-batch-size must be positive")
    if args.probe_batch_size < 1:
        parser.error("probe-batch-size must be positive")
    if args.train_limit is not None and args.train_limit < 2:
        parser.error("train-limit must be at least 2")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("learning-rate must be a positive finite number")
    return args


def main() -> None:
    args = parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)

    train_images, train_labels, test_images, test_labels = load_local_mnist(
        args.dataset.expanduser()
    )
    structural_images = train_images
    if args.train_limit is not None:
        limit = min(args.train_limit, train_images.shape[0])
        subset_generator = torch.Generator(device="cpu").manual_seed(args.seed)
        subset = torch.randperm(train_images.shape[0], generator=subset_generator)[:limit]
        structural_images = train_images[subset]

    model = MNISTStructuralEncoder(architecture=args.architecture)
    random_baseline = MNISTStructuralEncoder(architecture=args.architecture)
    random_baseline.load_state_dict(model.state_dict())

    print(f"MNIST archive: {args.dataset.expanduser().resolve()}")
    print(
        f"Structural training: {structural_images.shape[0]} images, "
        f"{args.epochs} epoch(s), batch size {args.structural_batch_size}; "
        f"labels unused and per-image losses independent"
    )
    print(
        f"Linear probes: {train_images.shape[0]} labeled train images; "
        f"final accuracy on {test_images.shape[0]} held-out test images"
    )
    started = time.monotonic()
    train_structural(
        model,
        structural_images,
        args.epochs,
        args.structural_batch_size,
        args.learning_rate,
        args.seed,
    )
    print(f"Structural training elapsed: {time.monotonic() - started:.1f}s")
    if args.save_checkpoint is not None:
        save_checkpoint(
            args.save_checkpoint.expanduser(),
            model,
            {
                "dataset": "MNIST",
                "seed": args.seed,
                "epochs": args.epochs,
                "structural_batch_size": args.structural_batch_size,
                "learning_rate": args.learning_rate,
                "objective": "SingleSampleStructuralLoss",
            },
        )
        print(f"Saved trained weights: {args.save_checkpoint.expanduser()}")

    probe_train_images = train_images
    probe_train_labels = train_labels
    for name, encoder in (("random baseline", random_baseline), ("trained", model)):
        train_features = extract_features(
            encoder, probe_train_images, args.probe_batch_size
        )
        test_features = extract_features(encoder, test_images, args.probe_batch_size)
        accuracy = train_linear_probe(
            train_features,
            probe_train_labels,
            test_features,
            test_labels,
            args.probe_epochs,
            args.probe_batch_size,
            args.seed,
        )
        print(f"{name} frozen-feature test accuracy: {accuracy:.4%}")


if __name__ == "__main__":
    main()
