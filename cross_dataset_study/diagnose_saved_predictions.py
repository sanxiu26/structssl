"""Recompute structural-loss components from saved test predictions."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from numpy.typing import NDArray


ROOT = Path(__file__).resolve().parent
DEFAULT_REPRESENTATIONS = ROOT / "representations"
DEFAULT_OUTPUT = ROOT / "results" / "saved_prediction_loss_diagnostics.csv"
DATASETS = ("MNIST", "Fashion-MNIST", "KMNIST", "USPS", "CIFAR-10", "SVHN")
SEEDS = (17, 18, 19)
TEMPERATURE = 0.25
EPS = 1e-8


def _softmax(values: NDArray[np.float64]) -> NDArray[np.float64]:
    shifted = values - values.max(axis=-1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=-1, keepdims=True)


def loss_components(
    target_mass: NDArray[np.float64],
    target_orientation: NDArray[np.float64],
    predicted_mass: NDArray[np.float64],
    predicted_orientation: NDArray[np.float64],
) -> dict[str, float]:
    arrays = tuple(
        np.asarray(value, dtype=np.float64)
        for value in (
            target_mass,
            target_orientation,
            predicted_mass,
            predicted_orientation,
        )
    )
    target_mass, target_orientation, predicted_mass, predicted_orientation = arrays
    if (
        target_mass.ndim != 2
        or target_mass.shape[0] == 0
        or target_mass.shape[1] < 2
        or any(value.shape != target_mass.shape for value in arrays[1:])
    ):
        raise ValueError("all mass and orientation arrays must share a non-empty [N, P] shape")
    if any(not np.isfinite(value).all() for value in arrays):
        raise ValueError("mass and orientation arrays must be finite")
    if np.any(target_mass < 0) or np.any(predicted_mass < 0):
        raise ValueError("mass values must be nonnegative")
    if not np.allclose(target_mass.sum(axis=1), 1.0, atol=1e-5):
        raise ValueError("target mass rows must sum to one")
    if not np.allclose(predicted_mass.sum(axis=1), 1.0, atol=1e-5):
        raise ValueError("predicted mass rows must sum to one")

    target_outer = target_mass[:, :, None] * target_mass[:, None, :]
    predicted_outer = predicted_mass[:, :, None] * predicted_mass[:, None, :]
    energy = np.square(predicted_outer - target_outer).sum(axis=(1, 2)).mean()

    def tilted(mass: NDArray[np.float64], orientation: NDArray[np.float64]) -> NDArray[np.float64]:
        log_mass = np.full_like(mass, -np.inf)
        positive = mass > 0
        log_mass[positive] = np.log(mass[positive])
        plus = _softmax(log_mass + orientation / TEMPERATURE)
        minus = _softmax(log_mass - orientation / TEMPERATURE)
        return np.stack((plus, minus), axis=1)

    target_peaks = tilted(target_mass, target_orientation)
    predicted_peaks = tilted(predicted_mass, predicted_orientation)
    peaks = np.square(predicted_peaks - target_peaks).sum(axis=-1).mean()

    first, second = np.triu_indices(target_mass.shape[1], k=1)

    def pair_relations(
        orientation: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        first_values = orientation[:, first]
        second_values = orientation[:, second]
        denominator = np.abs(first_values) + np.abs(second_values) + EPS
        difference = (first_values - second_values) / denominator
        cancellation = (first_values + second_values) / denominator
        return difference, cancellation

    target_difference, target_cancellation = pair_relations(target_orientation)
    predicted_difference, predicted_cancellation = pair_relations(predicted_orientation)
    pair_error = 0.5 * (
        np.square(predicted_difference - target_difference)
        + np.square(predicted_cancellation - target_cancellation)
    )
    pair_weights = target_mass[:, first] + target_mass[:, second]
    pair_weights /= pair_weights.sum(axis=-1, keepdims=True)
    relations = (pair_weights * pair_error).sum(axis=-1).mean()
    return {
        "energy_loss": float(energy),
        "peak_loss": float(peaks),
        "relation_loss": float(relations),
        "total_loss": float(energy + peaks + relations),
    }


def _archive_path(representation_dir: Path, dataset: str, seed: int) -> Path:
    if dataset == "MNIST":
        return representation_dir / f"mnist_seed{seed}_matched.npz"
    slug = {
        "Fashion-MNIST": "fashion_mnist",
        "CIFAR-10": "cifar10",
    }.get(dataset, dataset.lower())
    return representation_dir / slug / f"structural_seed_{seed}.npz"


def _read_archive(
    path: Path, dataset: str
) -> tuple[int, NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    with np.load(path, allow_pickle=False) as archive:
        seed_key = "training_seed" if dataset == "MNIST" else "seed"
        seed = int(archive[seed_key])
        if dataset == "MNIST":
            keys = (
                "test_target_mass",
                "test_target_orientation",
                "structural_test_predicted_mass",
                "structural_test_predicted_orientation",
            )
        else:
            keys = (
                "test_target_mass",
                "test_target_orientation",
                "test_predicted_mass",
                "test_predicted_orientation",
            )
        values = tuple(np.asarray(archive[key], dtype=np.float64) for key in keys)
    return (seed, *values)


def _mass_metrics(values: NDArray[np.float64]) -> tuple[float, float, float]:
    safe_values = np.clip(values, 1e-300, 1.0)
    entropy = -(values * np.log(safe_values)).sum(axis=-1)
    normalized_entropy = entropy / np.log(values.shape[1])
    return (
        float(normalized_entropy.mean()),
        float(np.exp(entropy).mean()),
        float(values.max(axis=-1).mean()),
    )


def run_diagnostics(
    representation_dir: Path = DEFAULT_REPRESENTATIONS,
    output_path: Path = DEFAULT_OUTPUT,
) -> int:
    rows: list[dict[str, object]] = []
    for dataset in DATASETS:
        for expected_seed in SEEDS:
            path = _archive_path(representation_dir, dataset, expected_seed)
            if not path.is_file():
                raise FileNotFoundError(f"saved representation not found: {path}")
            (
                seed,
                target_mass,
                target_orientation,
                trained_mass,
                trained_orientation,
            ) = _read_archive(path, dataset)
            if seed != expected_seed:
                raise ValueError(f"{path} contains seed {seed}, expected {expected_seed}")

            uniform_mass = np.full_like(target_mass, 1.0 / target_mass.shape[1])
            zero_orientation = np.zeros_like(target_orientation)
            for prediction_name, mass, orientation in (
                ("trained", trained_mass, trained_orientation),
                ("uniform_mass_zero_orientation", uniform_mass, zero_orientation),
            ):
                losses = loss_components(
                    target_mass, target_orientation, mass, orientation
                )
                target_entropy, target_cells, target_max_mass = _mass_metrics(
                    target_mass
                )
                prediction_entropy, prediction_cells, prediction_max_mass = (
                    _mass_metrics(mass)
                )
                rows.append(
                    {
                        "dataset": dataset,
                        "seed": seed,
                        "target_split": "official_test",
                        "prediction": prediction_name,
                        **losses,
                        "target_normalized_mass_entropy": target_entropy,
                        "target_effective_cells": target_cells,
                        "target_mean_max_mass": target_max_mass,
                        "predicted_normalized_mass_entropy": prediction_entropy,
                        "predicted_effective_cells": prediction_cells,
                        "predicted_mean_max_mass": prediction_max_mass,
                        "target_orientation_std": float(
                            target_orientation.std(axis=1).mean()
                        ),
                        "predicted_orientation_std": float(
                            orientation.std(axis=1).mean()
                        ),
                    }
                )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fields = tuple(rows[0])
    with output_path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--representations", type=Path, default=DEFAULT_REPRESENTATIONS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    count = run_diagnostics(args.representations, args.output)
    print(f"wrote {count} test-set diagnostic rows to {args.output}")


if __name__ == "__main__":
    main()
