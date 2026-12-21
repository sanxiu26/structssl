"""Probe saved direction heads on synthetic stripe and checkerboard images."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from structural_learning.loss import SingleSampleStructuralLoss
from structural_learning.model import load_checkpoint

from .cifar10_models import load_cifar10_checkpoint
from .svhn_models import load_svhn_checkpoint


ROOT = Path(__file__).resolve().parent
DEFAULT_CHECKPOINTS = ROOT / "checkpoints"
DEFAULT_OUTPUT = ROOT / "results" / "synthetic_direction_diagnostics.csv"
DATASETS = ("MNIST", "Fashion-MNIST", "KMNIST", "USPS", "CIFAR-10", "SVHN")
SEEDS = (17, 18, 19)
FREQUENCIES = (2.0, 3.0, 4.0, 5.0)
PHASES = (0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)


def _checkpoint_path(root: Path, dataset: str, seed: int) -> Path:
    if dataset == "MNIST":
        return root / "structural" / "mnist" / f"seed_{seed}.pt"
    slug = {
        "Fashion-MNIST": "fashion_mnist",
        "CIFAR-10": "cifar10",
    }.get(dataset, dataset.lower())
    return root / slug / "structural" / f"seed_{seed}.pt"


def _load_model(dataset: str, checkpoint: Path):
    if dataset == "CIFAR-10":
        model, _ = load_cifar10_checkpoint(checkpoint)
    elif dataset == "SVHN":
        model, _ = load_svhn_checkpoint(checkpoint)
    else:
        model, _ = load_checkpoint(checkpoint)
    model.eval()
    return model


def _make_patterns(grid_size: int) -> tuple[np.ndarray, np.ndarray]:
    size = 4 * grid_size
    axis = np.arange(size, dtype=np.float32) / size
    x, y = np.meshgrid(axis, axis)
    images: list[np.ndarray] = []
    families: list[str] = []
    for family in ("vertical", "horizontal", "diagonal", "checkerboard"):
        for frequency in FREQUENCIES:
            for phase in PHASES:
                phase_x = phase
                phase_y = PHASES[(PHASES.index(phase) + 1) % len(PHASES)]
                if family == "vertical":
                    values = 0.5 + 0.5 * np.sin(
                        2 * np.pi * frequency * x + phase_x
                    )
                elif family == "horizontal":
                    values = 0.5 + 0.5 * np.sin(
                        2 * np.pi * frequency * y + phase_y
                    )
                elif family == "diagonal":
                    values = 0.5 + 0.5 * np.sin(
                        2 * np.pi * frequency * (x + y) / np.sqrt(2) + phase
                    )
                else:
                    values = 0.5 + 0.5 * (
                        np.sin(2 * np.pi * frequency * x + phase_x)
                        * np.sin(2 * np.pi * frequency * y + phase_y)
                    )
                images.append(values.astype(np.float32))
                families.append(family)
    return np.stack(images), np.asarray(families)


@torch.no_grad()
def _evaluate(
    model,
    images: np.ndarray,
    families: np.ndarray,
    batch_size: int = 128,
) -> list[dict[str, object]]:
    channels = model.input_channels
    inputs = torch.from_numpy(images[:, None]).float()
    if channels == 3:
        inputs = inputs.repeat(1, 3, 1, 1)
    objective = SingleSampleStructuralLoss(grid_size=model.grid_size)
    masses: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    predictions: list[np.ndarray] = []
    for start in range(0, inputs.shape[0], batch_size):
        batch = inputs[start : start + batch_size]
        _, target_orientation, valid = objective._targets(batch)
        if not valid.all():
            raise ValueError("synthetic pattern unexpectedly has zero intensity")
        _, orientation_logits, _ = model(batch)
        masses.append(target_orientation.cpu().numpy())
        targets.append(families[start : start + batch.shape[0]])
        predictions.append(torch.tanh(orientation_logits).cpu().numpy())
    target_values = np.concatenate(masses)
    family_values = np.concatenate(targets)
    predicted_values = np.concatenate(predictions)

    rows = []
    for family in ("vertical", "horizontal", "diagonal", "checkerboard"):
        mask = family_values == family
        target = target_values[mask].reshape(-1)
        predicted = predicted_values[mask].reshape(-1)
        active = np.abs(target) >= 0.05
        correlation = (
            float(np.corrcoef(target, predicted)[0, 1])
            if target.std() > 0 and predicted.std() > 0
            else float("nan")
        )
        rows.append(
            {
                "pattern": family,
                "samples": int(mask.sum()),
                "target_orientation_mean": float(target.mean()),
                "predicted_orientation_mean": float(predicted.mean()),
                "target_orientation_std": float(target.std()),
                "predicted_orientation_std": float(predicted.std()),
                "orientation_mae": float(np.abs(target - predicted).mean()),
                "sign_accuracy_when_target_active": (
                    float(np.mean(np.sign(target[active]) == np.sign(predicted[active])))
                    if active.any()
                    else float("nan")
                ),
                "orientation_pearson_correlation": correlation,
            }
        )
    return rows


def run_diagnostics(
    checkpoint_dir: Path = DEFAULT_CHECKPOINTS,
    output_path: Path = DEFAULT_OUTPUT,
) -> int:
    torch.set_num_threads(1)
    rows: list[dict[str, object]] = []
    for dataset in DATASETS:
        for seed in SEEDS:
            path = _checkpoint_path(checkpoint_dir, dataset, seed)
            if not path.is_file():
                raise FileNotFoundError(f"saved checkpoint not found: {path}")
            model = _load_model(dataset, path)
            images, families = _make_patterns(model.grid_size)
            for metrics in _evaluate(model, images, families):
                rows.append(
                    {
                        "dataset": dataset,
                        "seed": seed,
                        "checkpoint": str(path),
                        **metrics,
                    }
                )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, default=DEFAULT_CHECKPOINTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    count = run_diagnostics(args.checkpoints, args.output)
    print(f"wrote {count} synthetic-pattern rows to {args.output}")


if __name__ == "__main__":
    main()
