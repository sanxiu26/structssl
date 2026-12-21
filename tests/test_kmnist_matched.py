from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from cross_dataset_study.kmnist_models import (
    KMNISTMatchedBackboneClassifier,
    load_kmnist_checkpoint,
    save_kmnist_checkpoint,
)
from cross_dataset_study.train_kmnist_matched import load_local_kmnist


class KMNISTMatchedTests(unittest.TestCase):
    def test_local_loader_reads_train_and_official_test_archives(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            images = np.zeros((3, 28, 28), dtype=np.uint8)
            labels = np.asarray([0, 1, 2], dtype=np.uint8)
            for split in ("train", "test"):
                np.savez_compressed(root / f"kmnist-{split}-imgs.npz", images)
                np.savez_compressed(root / f"kmnist-{split}-labels.npz", labels)

            train_images, train_labels, test_images, test_labels = load_local_kmnist(
                root
            )

        self.assertEqual(tuple(train_images.shape), (3, 1, 28, 28))
        self.assertEqual(tuple(test_images.shape), (3, 1, 28, 28))
        self.assertEqual(train_images.dtype, torch.float32)
        self.assertEqual(train_labels.tolist(), [0, 1, 2])
        self.assertEqual(test_labels.tolist(), [0, 1, 2])

    def test_deep_classifier_checkpoint_round_trip(self) -> None:
        torch.manual_seed(17)
        model = KMNISTMatchedBackboneClassifier()
        images = torch.rand(2, 1, 28, 28)
        expected_logits = model(images)

        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint_path = Path(temporary_directory) / "kmnist.pt"
            save_kmnist_checkpoint(
                checkpoint_path,
                model,
                {"dataset": "KMNIST", "seed": 17},
            )
            restored, metadata = load_kmnist_checkpoint(checkpoint_path)

        torch.testing.assert_close(restored(images), expected_logits)
        self.assertEqual(metadata["dataset"], "KMNIST")
        self.assertEqual(tuple(restored.forward_features(images).shape), (2, 1568))

    def test_classifier_rejects_non_kmnist_image_shape(self) -> None:
        model = KMNISTMatchedBackboneClassifier()
        with self.assertRaisesRegex(ValueError, "expects"):
            model(torch.rand(2, 3, 28, 28))


if __name__ == "__main__":
    unittest.main()
