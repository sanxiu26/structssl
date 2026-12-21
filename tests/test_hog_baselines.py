import unittest

import numpy as np

from cross_dataset_study.hog_baselines import (
    create_hog,
    descriptor_size,
    extract_hog_descriptor,
    extract_hog_features,
    opencv_version,
)


class HogBaselineTests(unittest.TestCase):
    def test_descriptor_shape_matches_image_dimensions(self) -> None:
        image = np.zeros((32, 32), dtype=np.uint8)
        descriptor = extract_hog_descriptor(image)
        batch_descriptor = extract_hog_features(np.stack((image, image)))[0]

        self.assertEqual(descriptor.shape, (descriptor_size(32, 32),))
        self.assertTrue(np.isfinite(descriptor).all())
        np.testing.assert_array_equal(descriptor, batch_descriptor)
        self.assertTrue(opencv_version())

    def test_float_images_are_scaled_and_rgb_uses_strongest_channel_gradient(self) -> None:
        rows, columns = np.mgrid[:32, :32]
        vertical_gradient = (columns * 4).astype(np.uint8)
        horizontal_gradient = (rows * 8).astype(np.uint8)
        rgb = np.stack(
            (vertical_gradient, horizontal_gradient, np.zeros_like(rows, dtype=np.uint8)),
            axis=-1,
        )
        hog = create_hog(32, 32)
        rgb_gradient = hog.computeGradient(
            rgb,
            np.empty((32, 32, 2), dtype=np.float32),
            np.empty((32, 32, 2), dtype=np.uint8),
        )
        strongest_gray_gradient = hog.computeGradient(
            horizontal_gradient,
            np.empty((32, 32, 2), dtype=np.float32),
            np.empty((32, 32, 2), dtype=np.uint8),
        )

        np.testing.assert_allclose(
            rgb_gradient[0][1:-1, 1:-1], strongest_gray_gradient[0][1:-1, 1:-1]
        )
        np.testing.assert_array_equal(
            rgb_gradient[1][1:-1, 1:-1], strongest_gray_gradient[1][1:-1, 1:-1]
        )
        np.testing.assert_array_equal(
            extract_hog_descriptor(rgb / 255.0),
            extract_hog_descriptor(rgb),
        )

    def test_feature_batch_and_incompatible_stride_validation(self) -> None:
        images = np.zeros((2, 32, 32, 3), dtype=np.uint8)

        self.assertEqual(extract_hog_features(images).shape[0], 2)
        with self.assertRaises(ValueError):
            descriptor_size(31, 32)


if __name__ == "__main__":
    unittest.main()
