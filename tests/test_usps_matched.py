from __future__ import annotations

import bz2
import tempfile
import unittest
from pathlib import Path

import torch

from cross_dataset_study.train_usps_matched import load_local_usps
from cross_dataset_study.usps_models import (
    USPSMatchedBackboneClassifier,
    load_usps_checkpoint,
    save_usps_checkpoint,
)


class USPSMatchedTests(unittest.TestCase):
    def test_local_loader_reads_official_svm_light_partitions(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            lines = [
                f"{label} 1:-1 256:1\n"
                for label in range(1, 11)
            ]
            for filename in ("usps.bz2", "usps.t.bz2"):
                (root / filename).write_bytes(bz2.compress("".join(lines).encode()))

            train_images, train_labels, test_images, test_labels = load_local_usps(root)

        self.assertEqual(tuple(train_images.shape), (10, 1, 16, 16))
        self.assertEqual(tuple(test_images.shape), (10, 1, 16, 16))
        self.assertEqual(train_labels.tolist(), list(range(1, 10)) + [0])
        self.assertEqual(test_labels.tolist(), list(range(1, 10)) + [0])
        self.assertEqual(float(train_images[0, 0, 0, 0]), 0.0)
        self.assertEqual(float(train_images[0, 0, 15, 15]), 1.0)

    def test_wide_classifier_checkpoint_round_trip(self) -> None:
        torch.manual_seed(17)
        model = USPSMatchedBackboneClassifier()
        images = torch.rand(2, 1, 16, 16)
        expected_logits = model(images)

        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint_path = Path(temporary_directory) / "usps.pt"
            save_usps_checkpoint(
                checkpoint_path,
                model,
                {"dataset": "USPS", "seed": 17},
            )
            restored, metadata = load_usps_checkpoint(checkpoint_path)

        torch.testing.assert_close(restored(images), expected_logits)
        self.assertEqual(metadata["dataset"], "USPS")
        self.assertEqual(tuple(restored.forward_features(images).shape), (2, 1024))

    def test_classifier_rejects_non_usps_image_shape(self) -> None:
        model = USPSMatchedBackboneClassifier()
        with self.assertRaisesRegex(ValueError, "expects"):
            model(torch.rand(2, 1, 28, 28))


if __name__ == "__main__":
    unittest.main()
