"""Summarize the five-seed structural-learning study with t-based 95% CIs."""

from __future__ import annotations

import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path


EXPECTED_SEEDS = {17, 29, 43, 61, 79}
T_CRITICAL_95_DF4 = 2.7764451051977987
INPUT_FIELDS = (
    "dataset",
    "preprocessing",
    "batch_size",
    "epochs",
    "seed",
    "baseline_test_accuracy",
    "trained_test_accuracy",
    "accuracy_delta_percentage_points",
    "mean_structural_loss",
    "structural_training_seconds",
)
SUMMARY_FIELDS = (
    "dataset",
    "preprocessing",
    "batch_size",
    "epochs",
    "seed_count",
    "seeds",
    "baseline_accuracy_mean_pct",
    "baseline_accuracy_95ci_low_pct",
    "baseline_accuracy_95ci_high_pct",
    "trained_accuracy_mean_pct",
    "trained_accuracy_95ci_low_pct",
    "trained_accuracy_95ci_high_pct",
    "accuracy_delta_mean_pp",
    "accuracy_delta_95ci_low_pp",
    "accuracy_delta_95ci_high_pp",
    "structural_loss_mean",
    "structural_loss_95ci_low",
    "structural_loss_95ci_high",
    "training_seconds_mean",
    "training_seconds_95ci_low",
    "training_seconds_95ci_high",
)
METRIC_FIELDS = (
    ("baseline_test_accuracy", "baseline_accuracy", "pct", 100.0),
    ("trained_test_accuracy", "trained_accuracy", "pct", 100.0),
    ("accuracy_delta_percentage_points", "accuracy_delta", "pp", 1.0),
    ("mean_structural_loss", "structural_loss", "", 1.0),
    ("structural_training_seconds", "training_seconds", "", 1.0),
)
DATASET_NAMES = {
    "mnist.npz": "MNIST",
    "fashion_mnist.npz": "Fashion-MNIST",
    "cifar-10-python.tar.gz": "CIFAR-10",
}


def _mean_and_ci(values: list[float], scale: float) -> tuple[float, float, float]:
    mean = statistics.mean(values)
    half_width = T_CRITICAL_95_DF4 * statistics.stdev(values) / math.sqrt(len(values))
    return (
        mean * scale,
        (mean - half_width) * scale,
        (mean + half_width) * scale,
    )


def summarize(input_csv: Path, output_csv: Path) -> int:
    groups: dict[tuple[str, str, str, str], list[dict[str, str]]] = defaultdict(list)
    with input_csv.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        missing_fields = set(INPUT_FIELDS).difference(reader.fieldnames or ())
        if missing_fields:
            raise ValueError(f"input CSV is missing columns: {sorted(missing_fields)}")
        for row in reader:
            key = (
                row["dataset"],
                row["preprocessing"],
                row["batch_size"],
                row["epochs"],
            )
            groups[key].append(row)
    if not groups:
        raise ValueError("input CSV contains no experiment rows")
    expected_groups = {
        (dataset_name, "256", epoch)
        for dataset_name in (
            "mnist.npz",
            "fashion_mnist.npz",
            "cifar-10-python.tar.gz",
        )
        for epoch in ("1", "3", "5")
    }
    actual_groups = {
        (Path(dataset).name, batch_size, epochs)
        for dataset, _, batch_size, epochs in groups
    }
    if actual_groups != expected_groups or len(groups) != len(expected_groups):
        missing = sorted(expected_groups - actual_groups)
        unexpected = sorted(actual_groups - expected_groups)
        raise ValueError(
            f"experiment matrix is incomplete or unexpected; "
            f"missing={missing}, unexpected={unexpected}"
        )

    summaries: list[dict[str, str]] = []
    for (dataset, preprocessing, batch_size, epochs), rows in sorted(groups.items()):
        seeds = [int(row["seed"]) for row in rows]
        if len(seeds) != len(EXPECTED_SEEDS) or set(seeds) != EXPECTED_SEEDS:
            raise ValueError(
                f"{Path(dataset).name}, batch {batch_size}, epoch {epochs}: "
                f"expected one row for seeds {sorted(EXPECTED_SEEDS)}, got {seeds}"
            )

        summary: dict[str, str] = {
            "dataset": DATASET_NAMES.get(Path(dataset).name, Path(dataset).name),
            "preprocessing": preprocessing,
            "batch_size": batch_size,
            "epochs": epochs,
            "seed_count": str(len(seeds)),
            "seeds": ";".join(str(seed) for seed in sorted(seeds)),
        }
        for input_name, output_name, suffix, scale in METRIC_FIELDS:
            values = [float(row[input_name]) for row in rows]
            if not all(math.isfinite(value) for value in values):
                raise ValueError(f"{input_name} contains a non-finite value")
            mean, low, high = _mean_and_ci(values, scale)
            column_suffix = f"_{suffix}" if suffix else ""
            summary[f"{output_name}_mean{column_suffix}"] = f"{mean:.8f}"
            low_name = f"{output_name}_95ci_low{column_suffix}"
            high_name = f"{output_name}_95ci_high{column_suffix}"
            summary[low_name] = f"{low:.8f}"
            summary[high_name] = f"{high:.8f}"
        summaries.append(summary)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(summaries)
    return len(summaries)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    results_dir = Path(__file__).resolve().parents[1] / "results"
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=results_dir / "rgb_multiseed_core_results.csv",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=results_dir / "rgb_multiseed_core_summary.csv",
    )
    args = parser.parse_args()
    count = summarize(args.input_csv.expanduser(), args.output_csv.expanduser())
    print(f"Wrote {count} five-seed summary rows to {args.output_csv.expanduser()}")


if __name__ == "__main__":
    main()
