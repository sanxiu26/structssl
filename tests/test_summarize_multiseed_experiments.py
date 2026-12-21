import csv
import tempfile
import unittest
from pathlib import Path

from structural_learning.summarize import (
    EXPECTED_SEEDS,
    INPUT_FIELDS,
    summarize,
)


class MultiSeedSummaryTests(unittest.TestCase):
    @staticmethod
    def write_results(path, missing=None):
        datasets = (
            ("/data/mnist.npz", "native 28x28 grayscale"),
            ("/data/fashion_mnist.npz", "native 28x28 grayscale"),
            (
                "/data/cifar-10-python.tar.gz",
                "native RGB 32x32 encoder input; luminance-derived structural targets",
            ),
        )
        with path.open("w", newline="", encoding="utf-8") as results:
            writer = csv.DictWriter(results, fieldnames=INPUT_FIELDS)
            writer.writeheader()
            for dataset, preprocessing in datasets:
                for epochs in (1, 3, 5):
                    for index, seed in enumerate(sorted(EXPECTED_SEEDS)):
                        if missing == (Path(dataset).name, str(epochs), seed):
                            continue
                        baseline = 0.80 + index * 0.02
                        writer.writerow(
                            {
                                "dataset": dataset,
                                "preprocessing": preprocessing,
                                "batch_size": "256",
                                "epochs": str(epochs),
                                "seed": str(seed),
                                "baseline_test_accuracy": str(baseline),
                                "trained_test_accuracy": str(baseline + 0.02),
                                "accuracy_delta_percentage_points": "2.0",
                                "mean_structural_loss": str(0.5 - index * 0.02),
                                "structural_training_seconds": str(10 + index),
                            }
                        )

    def test_summary_uses_seed_level_mean_and_t_interval(self):
        with tempfile.TemporaryDirectory() as directory:
            input_csv = Path(directory) / "results.csv"
            output_csv = Path(directory) / "summary.csv"
            self.write_results(input_csv)

            self.assertEqual(summarize(input_csv, output_csv), 9)
            with output_csv.open(newline="", encoding="utf-8") as summary_file:
                summaries = list(csv.DictReader(summary_file))
            summary = next(
                row
                for row in summaries
                if row["dataset"] == "MNIST" and row["epochs"] == "1"
            )

        self.assertEqual(summary["dataset"], "MNIST")
        self.assertEqual(summary["seed_count"], "5")
        self.assertEqual(summary["baseline_accuracy_mean_pct"], "84.00000000")
        self.assertLess(
            float(summary["baseline_accuracy_95ci_low_pct"]), 84.0
        )
        self.assertGreater(
            float(summary["baseline_accuracy_95ci_high_pct"]), 84.0
        )
        self.assertEqual(summary["accuracy_delta_mean_pp"], "2.00000000")

    def test_summary_rejects_missing_seed_runs(self):
        with tempfile.TemporaryDirectory() as directory:
            input_csv = Path(directory) / "results.csv"
            output_csv = Path(directory) / "summary.csv"
            self.write_results(input_csv, missing=("mnist.npz", "1", 17))

            with self.assertRaisesRegex(ValueError, "expected one row for seeds"):
                summarize(input_csv, output_csv)


if __name__ == "__main__":
    unittest.main()
