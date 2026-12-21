"""Plot saved training and validation curves for the matched CNN checks."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
DEFAULT_CURVES = ROOT / "results" / "supervised_convergence"
DEFAULT_OUTPUT = ROOT.parent / "manuscript" / "figures" / "supervised_convergence.pdf"
DATASETS = ("MNIST", "Fashion-MNIST", "CIFAR-10", "SVHN")
SLUGS = {
    "MNIST": "mnist",
    "Fashion-MNIST": "fashion_mnist",
    "CIFAR-10": "cifar_10",
    "SVHN": "svhn",
}


def _read_curve(path: Path) -> dict[str, list[float]]:
    if not path.is_file():
        raise FileNotFoundError(f"training curve not found: {path}")
    with path.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    required = {
        "epoch",
        "train_loss",
        "train_accuracy",
        "validation_loss",
        "validation_accuracy",
    }
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"training curve is empty or missing columns: {path}")
    curve = {
        name: [float(row[name]) for row in rows]
        for name in sorted(required)
    }
    if any(not math.isfinite(value) for values in curve.values() for value in values):
        raise ValueError(f"training curve contains non-finite values: {path}")
    epochs = curve["epoch"]
    if epochs != list(range(1, len(epochs) + 1)):
        raise ValueError(f"training curve epochs are not consecutive: {path}")
    return curve


def plot_curves(
    curve_dir: Path = DEFAULT_CURVES,
    output_path: Path = DEFAULT_OUTPUT,
    seed: int = 17,
) -> Path:
    curves = {
        dataset: _read_curve(curve_dir / f"{SLUGS[dataset]}_seed_{seed}_curve.csv")
        for dataset in DATASETS
    }
    figure, axes = plt.subplots(
        len(DATASETS), 2, figsize=(10, 11), squeeze=False, constrained_layout=True
    )
    for row, dataset in enumerate(DATASETS):
        curve = curves[dataset]
        epochs = curve["epoch"]
        accuracy_axis, loss_axis = axes[row]
        accuracy_axis.plot(
            epochs,
            [value * 100 for value in curve["train_accuracy"]],
            label="Training",
            linewidth=1.5,
        )
        accuracy_axis.plot(
            epochs,
            [value * 100 for value in curve["validation_accuracy"]],
            label="Validation",
            linewidth=1.5,
        )
        accuracy_axis.set_ylabel(f"{dataset}\nAccuracy (%)")
        accuracy_axis.set_ylim(0, 100)
        accuracy_axis.grid(alpha=0.25)
        loss_axis.plot(epochs, curve["train_loss"], label="Training", linewidth=1.5)
        loss_axis.plot(
            epochs,
            curve["validation_loss"],
            label="Validation",
            linewidth=1.5,
        )
        loss_axis.set_ylabel("Cross-entropy loss")
        loss_axis.grid(alpha=0.25)
        if row == 0:
            accuracy_axis.set_title("Training and validation accuracy")
            loss_axis.set_title("Training and validation loss")
        if row == len(DATASETS) - 1:
            accuracy_axis.set_xlabel("Epoch")
            loss_axis.set_xlabel("Epoch")
        if row == 0:
            accuracy_axis.legend(frameon=False, loc="lower right")
            loss_axis.legend(frameon=False, loc="upper right")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, bbox_inches="tight")
    plt.close(figure)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--curves", type=Path, default=DEFAULT_CURVES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    result = plot_curves(args.curves, args.output, args.seed)
    print(f"wrote convergence figure to {result}")


if __name__ == "__main__":
    main()
