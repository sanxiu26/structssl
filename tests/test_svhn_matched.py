from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from scipy.io import savemat

from cross_dataset_study.svhn_models import (
    SVHNMatchedClassifier,
    SVHNStructuralEncoder,
    load_svhn_checkpoint,
    save_svhn_checkpoint,
)
from cross_dataset_study.train_svhn_matched import _load_svhn_partition
from structural_learning.loss import SingleSampleStructuralLoss


class SVHNMatchedTests(unittest.TestCase):
    def test_partition_loader_maps_source_label_ten_to_zero(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "svhn.mat"
            images = np.zeros((32, 32, 3, 10), dtype=np.uint8)
            images[0, 0, 0, :] = np.arange(10, dtype=np.uint8) * 20
            labels = np.arange(1, 11, dtype=np.uint8).reshape(-1, 1)
            savemat(path, {"X": images, "y": labels})

            loaded_images, loaded_labels = _load_svhn_partition(path)

        self.assertEqual(tuple(loaded_images.shape), (10, 3, 32, 32))
        self.assertEqual(loaded_labels.tolist(), list(range(1, 10)) + [0])
        self.assertAlmostEqual(float(loaded_images[9, 0, 0, 0]), 180 / 255)

    def test_wide_models_match_rgb_grid_and_project_loss(self) -> None:
        images = torch.rand(2, 3, 32, 32)
        classifier = SVHNMatchedClassifier()
        structural = SVHNStructuralEncoder()

        self.assertEqual(tuple(classifier.forward_features(images).shape), (2, 4096))
        self.assertEqual(tuple(classifier(images).shape), (2, 10))
        energy, orientation, features = structural(images)
        self.assertEqual(tuple(energy.shape), (2, 64))
        self.assertEqual(tuple(orientation.shape), (2, 64))
        self.assertEqual(tuple(features.shape), (2, 64, 8, 8))
        loss = SingleSampleStructuralLoss(grid_size=8)(images, energy, orientation)
        self.assertTrue(torch.isfinite(loss))

    def test_classifier_checkpoint_round_trip(self) -> None:
        torch.manual_seed(17)
        model = SVHNMatchedClassifier()
        images = torch.rand(2, 3, 32, 32)
        expected = model(images)
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "svhn.pt"
            save_svhn_checkpoint(path, model, {"dataset": "SVHN"})
            restored, metadata = load_svhn_checkpoint(path)
        self.assertIsInstance(restored, SVHNMatchedClassifier)
        torch.testing.assert_close(restored(images), expected)
        self.assertEqual(metadata["dataset"], "SVHN")


if __name__ == "__main__":
    unittest.main()
