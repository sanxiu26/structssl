import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from structural_learning.experiments import (
    _convert_cifar_images,
    _convert_cifar_rgb_native,
    parse_args,
)
from structural_learning.model import (
    MNISTStructuralEncoder,
    load_checkpoint,
    save_checkpoint,
)


class DatasetPreprocessingTests(unittest.TestCase):
    def test_native_rgb_uses_a_separate_default_results_file(self):
        with patch("sys.argv", ["runner", "--cifar-rgb-native"]):
            args = parse_args()

        self.assertEqual(
            args.results_csv.name, "rgb_cifar10_batch_epoch_results.csv"
        )
        self.assertEqual(args.results_csv.parent.name, "results")

    def test_grayscale_default_results_file_is_unchanged(self):
        with patch("sys.argv", ["runner"]):
            args = parse_args()

        self.assertEqual(args.results_csv.name, "mnist_batch_epoch_results.csv")
        self.assertEqual(args.results_csv.parent.name, "results")

    def test_cifar_rgb_is_converted_to_28x28_luminance(self):
        rgb_planes = np.zeros((3, 3, 32, 32), dtype=np.uint8)
        rgb_planes[0, 0] = 255
        rgb_planes[1, 1] = 255
        rgb_planes[2, 2] = 255
        converted = _convert_cifar_images(rgb_planes.reshape(3, 3072))

        self.assertEqual(converted.shape, (3, 28, 28))
        self.assertEqual(converted.dtype, np.uint8)
        self.assertTrue(np.all(converted[0] == 76))
        self.assertTrue(np.all(converted[1] == 150))
        self.assertTrue(np.all(converted[2] == 29))

    def test_native_cifar_conversion_preserves_rgb_and_32x32_resolution(self):
        rgb_planes = np.zeros((3, 3, 32, 32), dtype=np.uint8)
        rgb_planes[0, 0, 5, 7] = 123
        rgb_planes[1, 1, 11, 13] = 210
        rgb_planes[2, 2, 17, 19] = 45

        converted = _convert_cifar_rgb_native(rgb_planes.reshape(3, 3072))

        self.assertEqual(converted.shape, (3, 3, 32, 32))
        self.assertEqual(converted.dtype, np.uint8)
        np.testing.assert_array_equal(converted, rgb_planes)

    def test_rgb_encoder_maps_native_32x32_to_64_grid_cells(self):
        model = MNISTStructuralEncoder(input_channels=3, grid_size=8)
        energy, orientation, features = model(torch.rand(2, 3, 32, 32))

        self.assertEqual(energy.shape, (2, 64))
        self.assertEqual(orientation.shape, (2, 64))
        self.assertEqual(features.shape, (2, 32, 8, 8))

    def test_wide_encoder_has_more_parameters_and_keeps_grid_shape(self):
        compact = MNISTStructuralEncoder(input_channels=3, grid_size=8)
        wide = MNISTStructuralEncoder(
            input_channels=3, grid_size=8, architecture="wide"
        )
        self.assertGreater(
            sum(parameter.numel() for parameter in wide.parameters()),
            sum(parameter.numel() for parameter in compact.parameters()),
        )
        energy, orientation, features = wide(torch.rand(2, 3, 32, 32))
        self.assertEqual(energy.shape, (2, 64))
        self.assertEqual(orientation.shape, (2, 64))
        self.assertEqual(features.shape, (2, 64, 8, 8))

    def test_deep_encoder_preserves_grid_and_expands_receptive_field(self):
        compact = MNISTStructuralEncoder()
        deep = MNISTStructuralEncoder(architecture="deep")
        energy, orientation, features = deep(torch.rand(2, 1, 28, 28))

        self.assertEqual(energy.shape, (2, 49))
        self.assertEqual(orientation.shape, (2, 49))
        self.assertEqual(features.shape, (2, 32, 7, 7))
        self.assertGreater(
            sum(parameter.numel() for parameter in deep.parameters()),
            sum(parameter.numel() for parameter in compact.parameters()),
        )

    def test_checkpoint_round_trip_preserves_weights_and_metadata(self):
        torch.manual_seed(19)
        model = MNISTStructuralEncoder(architecture="wide")
        images = torch.rand(2, 1, 28, 28)
        expected = model(images)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            save_checkpoint(path, model, {"dataset": "MNIST", "seed": 19})
            restored, metadata = load_checkpoint(path)
        self.assertEqual(metadata, {"dataset": "MNIST", "seed": 19})
        for expected_tensor, actual_tensor in zip(expected, restored(images)):
            torch.testing.assert_close(expected_tensor, actual_tensor)


if __name__ == "__main__":
    unittest.main()
