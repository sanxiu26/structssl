from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from cross_dataset_study.cifar10_models import (
    Cifar10MatchedClassifier,
    Cifar10StructuralEncoder,
    load_cifar10_checkpoint,
    save_cifar10_checkpoint,
)
from cross_dataset_study.train_cifar10_matched import _random_crop_flip
from structural_learning.loss import SingleSampleStructuralLoss


class Cifar10MatchedTests(unittest.TestCase):
    def test_compact_classifier_and_structural_encoder_shapes(self) -> None:
        images = torch.rand(2, 3, 32, 32)
        classifier = Cifar10MatchedClassifier()
        structural = Cifar10StructuralEncoder()

        self.assertEqual(tuple(classifier.forward_features(images).shape), (2, 2048))
        self.assertEqual(tuple(classifier(images).shape), (2, 10))
        energy, orientation, feature_map = structural(images)
        self.assertEqual(tuple(energy.shape), (2, 64))
        self.assertEqual(tuple(orientation.shape), (2, 64))
        self.assertEqual(tuple(feature_map.shape), (2, 32, 8, 8))

    def test_structural_model_uses_project_loss_on_rgb_batch(self) -> None:
        model = Cifar10StructuralEncoder()
        images = torch.rand(2, 3, 32, 32)
        energy, orientation, _ = model(images)
        loss = SingleSampleStructuralLoss(grid_size=8)(
            images, energy, orientation
        )
        self.assertTrue(torch.isfinite(loss))
        loss.backward()

    def test_augmentation_is_deterministic_and_preserves_input_shape(self) -> None:
        images = torch.rand(4, 3, 32, 32)
        first = _random_crop_flip(images, torch.Generator().manual_seed(17))
        second = _random_crop_flip(images, torch.Generator().manual_seed(17))
        torch.testing.assert_close(first, second)
        self.assertEqual(tuple(first.shape), tuple(images.shape))
        self.assertGreaterEqual(float(first.min()), 0.0)
        self.assertLessEqual(float(first.max()), 1.0)

    def test_classifier_checkpoint_round_trip(self) -> None:
        torch.manual_seed(17)
        model = Cifar10MatchedClassifier()
        images = torch.rand(2, 3, 32, 32)
        expected = model(images)
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "cifar10.pt"
            save_cifar10_checkpoint(path, model, {"dataset": "CIFAR-10"})
            restored, metadata = load_cifar10_checkpoint(path)
        self.assertIsInstance(restored, Cifar10MatchedClassifier)
        torch.testing.assert_close(restored(images), expected)
        self.assertEqual(metadata["dataset"], "CIFAR-10")


if __name__ == "__main__":
    unittest.main()
