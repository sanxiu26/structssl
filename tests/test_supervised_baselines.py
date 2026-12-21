import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from cross_dataset_study.supervised_models import (
    MNISTClassifier,
    MNISTMatchedBackboneClassifier,
    load_mnist_checkpoint,
    load_matched_backbone_checkpoint,
    save_matched_backbone_checkpoint,
)
from cross_dataset_study.train_mnist_matched_backbone import (
    _append_result as append_matched_backbone_result,
    save_test_representations,
)
from cross_dataset_study.train_mnist_matched_backbone import (
    RESULT_FIELDS as MATCHED_BACKBONE_RESULT_FIELDS,
)
from cross_dataset_study.train_mnist_matched_structural import (
    _append_result as append_matched_structural_result,
)
from cross_dataset_study.train_mnist_matched_structural import (
    RESULT_FIELDS as MATCHED_STRUCTURAL_RESULT_FIELDS,
)
from cross_dataset_study.analyze_mnist_matched_backbone import (
    _per_class_accuracy,
)
from cross_dataset_study.compare_mnist_matched_representations import (
    _accuracy_by_class,
    _linear_cka,
)
from cross_dataset_study.fashion_models import (
    FashionMatchedBackboneClassifier,
    load_fashion_checkpoint,
    save_fashion_checkpoint,
)
from cross_dataset_study.summarize_mnist_seed_sweep import (
    summarize_rows,
)
from cross_dataset_study.train_fashion_matched import (
    load_local_fashion_mnist,
    run_seed as run_fashion_seed,
)
from cross_dataset_study.train_mnist_supervised import (
    stratified_mnist_split,
    train_mnist,
)


class SupervisedBaselineTests(unittest.TestCase):
    def test_matched_mnist_result_writers_replace_seed_rows_on_overwrite(self):
        cases = (
            (append_matched_backbone_result, MATCHED_BACKBONE_RESULT_FIELDS),
            (append_matched_structural_result, MATCHED_STRUCTURAL_RESULT_FIELDS),
        )
        for append_result, fields in cases:
            with self.subTest(fields=fields[0]), tempfile.TemporaryDirectory() as temporary:
                path = Path(temporary) / "results.csv"
                first = {field: field for field in fields}
                first.update(
                    dataset="MNIST",
                    split_seed="17",
                    training_seed="29",
                    epochs="5",
                )
                append_result(path, first)

                updated = {**first, "epochs": "10"}
                append_result(path, updated, overwrite=True)

                with path.open(newline="", encoding="utf-8") as source:
                    rows = list(csv.DictReader(source))
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["epochs"], "10")

    def test_matched_mnist_result_writers_reject_duplicate_seed_without_overwrite(self):
        cases = (
            (append_matched_backbone_result, MATCHED_BACKBONE_RESULT_FIELDS),
            (append_matched_structural_result, MATCHED_STRUCTURAL_RESULT_FIELDS),
        )
        for append_result, fields in cases:
            with self.subTest(fields=fields[0]), tempfile.TemporaryDirectory() as temporary:
                path = Path(temporary) / "results.csv"
                row = {field: field for field in fields}
                row.update(dataset="MNIST", split_seed="17", training_seed="29")
                append_result(path, row)

                with self.assertRaises(FileExistsError):
                    append_result(path, row)

    def test_mnist_split_is_disjoint_and_class_stratified(self):
        labels = np.repeat(np.arange(10), 100)
        train, validation = stratified_mnist_split(labels, 100, seed=17)

        self.assertEqual(len(train), 900)
        self.assertEqual(len(validation), 100)
        self.assertTrue(set(train).isdisjoint(validation))
        np.testing.assert_array_equal(np.bincount(labels[train]), [90] * 10)
        np.testing.assert_array_equal(np.bincount(labels[validation]), [10] * 10)

    def test_mnist_classifier_requires_native_grayscale_shape(self):
        model = MNISTClassifier()
        images = torch.rand(2, 1, 28, 28)
        features = model.forward_features(images)
        self.assertEqual(features.shape, (2, 128))
        self.assertEqual(model.classify_features(features).shape, (2, 10))
        with self.assertRaisesRegex(ValueError, "expects"):
            model(torch.rand(2, 3, 32, 32))

    def test_matched_backbone_classifier_round_trips_checkpoint(self):
        torch.manual_seed(3)
        model = MNISTMatchedBackboneClassifier()
        images = torch.rand(2, 1, 28, 28)
        expected = model(images)
        self.assertEqual(model.forward_features(images).shape, (2, 1568))
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "matched.pt"
            save_matched_backbone_checkpoint(
                checkpoint, model, {"dataset": "MNIST", "seed": 3}
            )
            restored, metadata = load_matched_backbone_checkpoint(checkpoint)
        self.assertEqual(metadata, {"dataset": "MNIST", "seed": 3})
        torch.testing.assert_close(expected, restored(images))

    def test_matched_backbone_saves_representations_and_labels(self):
        torch.manual_seed(5)
        model = MNISTMatchedBackboneClassifier()
        images = torch.rand(3, 1, 28, 28)
        labels = torch.tensor([2, 4, 7])
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "representations.npz"
            accuracy = save_test_representations(
                model, images, labels, path, batch_size=2, metadata={"seed": 5}
            )
            with np.load(path) as arrays:
                self.assertEqual(arrays["test_features"].shape, (3, 1568))
                self.assertEqual(arrays["test_logits"].shape, (3, 10))
                np.testing.assert_array_equal(arrays["test_labels"], labels.numpy())
                self.assertEqual(arrays["metadata"].item(), '{"seed": 5}')
        self.assertGreaterEqual(accuracy, 0)
        self.assertLessEqual(accuracy, 1)

    def test_per_class_accuracy_reports_each_observed_label(self):
        scores = _per_class_accuracy(
            np.asarray([0, 1, 1, 2]),
            np.asarray([0, 0, 1, 2]),
        )
        self.assertEqual(scores, {0: 0.5, 1: 1.0, 2: 1.0})

    def test_linear_cka_is_invariant_to_orthogonal_feature_rotation(self):
        features = np.asarray(
            [[0, 1], [1, 0], [1, 2], [3, 1], [2, 4]],
            dtype=np.float32,
        )
        rotation = np.asarray([[0, -1], [1, 0]], dtype=np.float32)
        self.assertAlmostEqual(_linear_cka(features, features @ rotation), 1.0, places=6)

    def test_comparison_reports_per_class_probe_accuracy(self):
        scores = _accuracy_by_class(
            np.asarray([0, 1, 1, 2]),
            np.asarray([0, 0, 1, 2]),
        )
        self.assertEqual(scores, {0: 0.5, 1: 1.0, 2: 1.0})

    def test_seed_sweep_summary_reports_paired_mean_and_sample_sd(self):
        rows = []
        for seed, structural_accuracy in ((17, 0.97), (18, 0.98)):
            row = {
                "dataset": "MNIST",
                "split_seed": "17",
                "training_seed": str(seed),
                "structural_linear_probe_test_accuracy": str(structural_accuracy),
                "supervised_direct_test_accuracy": "0.99",
                "supervised_linear_probe_test_accuracy": "0.995",
                "structural_embedding_between_class_variance_ratio": "0.30",
                "supervised_embedding_between_class_variance_ratio": "0.29",
                "linear_cka_between_test_embeddings": "0.80",
                "structural_probe_macro_accuracy": "0.97",
                "supervised_classifier_macro_accuracy": "0.99",
            }
            rows.append(row)
        summary = summarize_rows(rows, [17, 18], split_seed=17)
        self.assertEqual(summary["run_count"], 2)
        self.assertAlmostEqual(
            float(summary["structural_linear_probe_test_accuracy_mean"]), 0.975
        )
        self.assertAlmostEqual(
            float(summary["structural_linear_probe_test_accuracy_sample_sd"]),
            np.std([0.97, 0.98], ddof=1),
            places=5,
        )
        self.assertAlmostEqual(
            float(summary["supervised_probe_delta_vs_structural_pp_mean"]), 2.0
        )
        fashion_rows = [{**row, "dataset": "Fashion-MNIST"} for row in rows]
        fashion_summary = summarize_rows(
            fashion_rows, [17, 18], split_seed=17, dataset="Fashion-MNIST"
        )
        self.assertEqual(fashion_summary["dataset"], "Fashion-MNIST")

    def test_fashion_loader_and_wide_model_checkpoint(self):
        rng = np.random.default_rng(12)
        images = rng.integers(0, 256, (20, 28, 28), dtype=np.uint8)
        labels = np.repeat(np.arange(10), 2).astype(np.uint8)
        test_images = rng.integers(0, 256, (10, 28, 28), dtype=np.uint8)
        test_labels = np.arange(10, dtype=np.uint8)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = root / "fashion.npz"
            np.savez(
                archive,
                x_train=images,
                y_train=labels,
                x_test=test_images,
                y_test=test_labels,
            )
            train_x, train_y, test_x, _ = load_local_fashion_mnist(archive)
            self.assertEqual(tuple(train_x.shape), (20, 1, 28, 28))
            self.assertEqual(tuple(test_x.shape), (10, 1, 28, 28))
            self.assertEqual(int(train_y.max()), 9)

            model = FashionMatchedBackboneClassifier()
            sample = torch.rand(2, 1, 28, 28)
            self.assertEqual(model.forward_features(sample).shape, (2, 3136))
            expected_logits = model(sample)
            checkpoint = root / "fashion.pt"
            save_fashion_checkpoint(checkpoint, model, {"seed": 12})
            restored, metadata = load_fashion_checkpoint(checkpoint)
            self.assertEqual(metadata, {"seed": 12})
            torch.testing.assert_close(expected_logits, restored(sample))

    def test_fashion_seed_run_reloads_models_and_saves_test_representations(self):
        rng = np.random.default_rng(14)
        train_images = rng.integers(0, 256, (20, 28, 28), dtype=np.uint8)
        train_labels = np.repeat(np.arange(10), 2).astype(np.uint8)
        test_images = rng.integers(0, 256, (10, 28, 28), dtype=np.uint8)
        test_labels = np.arange(10, dtype=np.uint8)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = root / "fashion.npz"
            np.savez(
                dataset,
                x_train=train_images,
                y_train=train_labels,
                x_test=test_images,
                y_test=test_labels,
            )
            row = run_fashion_seed(
                seed=18,
                split_seed=17,
                dataset_path=dataset,
                split_path=root / "fashion_split.csv",
                checkpoint_dir=root / "checkpoints",
                representation_dir=root / "representations",
                results_path=root / "results.csv",
                epochs=1,
                batch_size=10,
                probe_epochs=1,
                validation_count=10,
                threads=1,
            )
            self.assertEqual(row["dataset"], "Fashion-MNIST")
            self.assertEqual(row["training_seed"], 18)
            self.assertEqual(row["split_seed"], 17)
            with np.load(root / "representations" / "supervised_seed_18.npz") as data:
                self.assertEqual(data["test_features"].shape, (10, 3136))
                np.testing.assert_array_equal(data["test_labels"], test_labels)
            with np.load(root / "representations" / "structural_seed_18.npz") as data:
                self.assertEqual(data["test_features"].shape, (10, 3136))
                np.testing.assert_array_equal(data["test_labels"], test_labels)

    def test_mnist_training_reloads_best_checkpoint_and_records_test_accuracy(self):
        rng = np.random.default_rng(4)
        train_images = rng.integers(0, 256, (20, 28, 28), dtype=np.uint8)
        train_labels = np.repeat(np.arange(10), 2).astype(np.uint8)
        test_images = rng.integers(0, 256, (10, 28, 28), dtype=np.uint8)
        test_labels = np.arange(10, dtype=np.uint8)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = root / "mnist.npz"
            np.savez(
                dataset,
                x_train=train_images,
                y_train=train_labels,
                x_test=test_images,
                y_test=test_labels,
            )
            result = train_mnist(
                dataset_path=dataset,
                checkpoint_path=root / "checkpoint.pt",
                results_path=root / "results.csv",
                split_path=root / "split.csv",
                epochs=1,
                batch_size=10,
                validation_count=10,
                seed=18,
                split_seed=17,
                threads=1,
            )

            model, metadata = load_mnist_checkpoint(root / "checkpoint.pt")
            self.assertEqual(metadata["best_epoch"], result["best_epoch"])
            self.assertEqual(metadata["seed"], 18)
            self.assertEqual(metadata["split_seed"], 17)
            self.assertEqual(model.num_classes, 10)
            self.assertTrue((root / "split.csv").is_file())
            with (root / "results.csv").open(newline="", encoding="utf-8") as source:
                row = next(csv.DictReader(source))
            self.assertEqual(row["dataset"], "MNIST")
            self.assertEqual(row["test_examples"], "10")
            self.assertEqual(row["seed"], "18")
            self.assertEqual(row["split_seed"], "17")
            self.assertAlmostEqual(
                float(row["reloaded_test_accuracy"]),
                result["reloaded_test_accuracy"],
            )


if __name__ == "__main__":
    unittest.main()
