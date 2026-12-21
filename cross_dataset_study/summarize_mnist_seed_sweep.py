"""Summarize paired MNIST representation comparisons across training seeds."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = ROOT / "results" / "mnist_matched_representation_comparison.csv"
DEFAULT_OUTPUT = ROOT / "results" / "mnist_matched_seed_sweep_summary.csv"
METRICS = (
    "structural_linear_probe_test_accuracy",
    "supervised_direct_test_accuracy",
    "supervised_linear_probe_test_accuracy",
    "structural_embedding_between_class_variance_ratio",
    "supervised_embedding_between_class_variance_ratio",
    "linear_cka_between_test_embeddings",
    "structural_probe_macro_accuracy",
    "supervised_classifier_macro_accuracy",
)
FIELDS = (
    "dataset",
    "split_seed",
    "training_seeds",
    "run_count",
    *(f"{metric}_mean" for metric in METRICS),
    *(f"{metric}_sample_sd" for metric in METRICS),
    "supervised_probe_delta_vs_structural_pp_mean",
    "supervised_probe_delta_vs_structural_pp_sample_sd",
    "direct_delta_vs_structural_probe_pp_mean",
    "direct_delta_vs_structural_probe_pp_sample_sd",
)


def summarize_rows(
    rows: list[dict[str, str]],
    seeds: list[int],
    split_seed: int,
    dataset: str = "MNIST",
) -> dict[str, object]:
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("at least two unique training seeds are required")
    selected: dict[int, dict[str, str]] = {}
    for row in rows:
        if row.get("dataset") != dataset or int(row["split_seed"]) != split_seed:
            continue
        training_seed = int(row["training_seed"])
        if training_seed in seeds:
            if training_seed in selected:
                raise ValueError(f"duplicate comparison row for seed {training_seed}")
            selected[training_seed] = row
    missing = sorted(set(seeds) - selected.keys())
    if missing:
        raise ValueError(f"missing completed comparison rows for seeds: {missing}")

    ordered = [selected[seed] for seed in seeds]
    values = {
        metric: np.asarray([float(row[metric]) for row in ordered], dtype=np.float64)
        for metric in METRICS
    }
    if not all(np.isfinite(metric_values).all() for metric_values in values.values()):
        raise ValueError("comparison metrics must be finite")
    probe_deltas = np.asarray(
        [
            (
                float(row["supervised_linear_probe_test_accuracy"])
                - float(row["structural_linear_probe_test_accuracy"])
            )
            * 100
            for row in ordered
        ],
        dtype=np.float64,
    )
    direct_deltas = np.asarray(
        [
            (
                float(row["supervised_direct_test_accuracy"])
                - float(row["structural_linear_probe_test_accuracy"])
            )
            * 100
            for row in ordered
        ],
        dtype=np.float64,
    )
    result: dict[str, object] = {
        "dataset": dataset,
        "split_seed": split_seed,
        "training_seeds": ",".join(str(seed) for seed in seeds),
        "run_count": len(seeds),
    }
    for metric, metric_values in values.items():
        result[f"{metric}_mean"] = f"{metric_values.mean():.6f}"
        result[f"{metric}_sample_sd"] = f"{metric_values.std(ddof=1):.6f}"
    result["supervised_probe_delta_vs_structural_pp_mean"] = (
        f"{probe_deltas.mean():.4f}"
    )
    result["supervised_probe_delta_vs_structural_pp_sample_sd"] = (
        f"{probe_deltas.std(ddof=1):.4f}"
    )
    result["direct_delta_vs_structural_probe_pp_mean"] = (
        f"{direct_deltas.mean():.4f}"
    )
    result["direct_delta_vs_structural_probe_pp_sample_sd"] = (
        f"{direct_deltas.std(ddof=1):.4f}"
    )
    return result


def summarize(
    input_csv: Path,
    output_csv: Path,
    seeds: list[int],
    split_seed: int,
    dataset: str = "MNIST",
) -> dict[str, object]:
    if split_seed < 0:
        raise ValueError("split_seed must be nonnegative")
    with input_csv.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        rows = list(reader)
        if not rows:
            raise ValueError(f"comparison CSV is empty: {input_csv}")
    result = summarize_rows(rows, seeds, split_seed, dataset)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerow(result)
    print(
        f"summarized {result['run_count']} seeds on split {split_seed} "
        f"to {output_csv}"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 18, 19])
    parser.add_argument("--split-seed", type=int, default=17)
    parser.add_argument("--dataset", default="MNIST")
    args = parser.parse_args()
    summarize(
        args.input_csv.expanduser(),
        args.output_csv.expanduser(),
        args.seeds,
        args.split_seed,
        args.dataset,
    )


if __name__ == "__main__":
    main()
