import unittest

import numpy as np

from cross_dataset_study.analysis import (
    between_class_variance_ratio,
    denominator_sensitivity,
    evaluate_frozen_features,
    image_structural_targets,
    ratio_common_scale_error,
    ratio_perturbation_amplification,
    structural_descriptors,
)


class CrossDatasetAnalysisTests(unittest.TestCase):
    def test_descriptors_are_normalized_and_pairwise_ratios_are_bounded(self):
        mass = np.array([[0.7, 0.3, 0.0, 0.0]])
        orientation = np.array([[-0.6, 0.2, 0.0, 0.0]])

        result = structural_descriptors(mass, orientation)

        np.testing.assert_allclose(result.energy_outer.reshape(1, 4, 4).sum(), 1.0)
        np.testing.assert_allclose(result.positive_peak.sum(axis=1), 1.0)
        np.testing.assert_allclose(result.negative_peak.sum(axis=1), 1.0)
        np.testing.assert_allclose(result.pair_weights.sum(axis=1), 1.0)
        self.assertLessEqual(np.abs(result.relative_difference).max(), 1.0)
        self.assertLessEqual(np.abs(result.cancellation).max(), 1.0)

    def test_image_targets_handle_blank_images_without_nan(self):
        images = np.zeros((2, 1, 28, 28), dtype=np.float32)
        images[1, 0, 8:20, 12:16] = 1.0

        mass, orientation, valid = image_structural_targets(images)

        self.assertFalse(valid[0])
        self.assertTrue(valid[1])
        np.testing.assert_allclose(mass[0], 0.0)
        np.testing.assert_allclose(mass[1].sum(), 1.0, atol=1e-7)
        self.assertTrue(np.isfinite(orientation).all())

    def test_between_class_ratio_is_high_for_separated_labels(self):
        features = np.array([[0.0, 0.0], [0.1, 0.0], [5.0, 5.0], [5.1, 5.0]])
        labels = np.array([0, 0, 1, 1])

        score = between_class_variance_ratio(features, labels)

        self.assertGreater(score, 0.99)

    def test_frozen_feature_probes_score_a_separable_example(self):
        train = np.array([[0.0, 0.0], [0.1, 0.0], [4.9, 5.0], [5.0, 5.1]])
        train_labels = np.array([0, 0, 1, 1])
        test = np.array([[0.2, 0.0], [4.8, 5.0]])
        test_labels = np.array([0, 1])

        scores = evaluate_frozen_features(
            train, train_labels, test, test_labels, neighbors=1
        )

        self.assertGreaterEqual(scores["linear_probe_accuracy"], 0.0)
        self.assertLessEqual(scores["linear_probe_accuracy"], 1.0)
        self.assertEqual(scores["knn_accuracy"], 1.0)
        self.assertGreater(scores["train_between_class_variance_ratio"], 0.99)

    def test_validation_cannot_introduce_a_probe_class(self):
        train = np.array([[0.0, 0.0], [0.1, 0.0], [4.9, 5.0], [5.0, 5.1]])
        train_labels = np.array([0, 0, 1, 1])
        test = np.array([[0.2, 0.0], [4.8, 5.0]])

        with self.assertRaisesRegex(ValueError, "test labels"):
            evaluate_frozen_features(
                train, train_labels, test, np.array([0, 2]), neighbors=1
            )

    def test_denominator_sensitivity_uses_foreground_pair_weights(self):
        mass = np.array([[0.5, 0.5, 0.0, 0.0]])
        orientation = np.array([[0.8, -0.8, 0.0, 0.0]])

        result = denominator_sensitivity(mass, orientation)

        self.assertGreaterEqual(
            result["foreground_weighted_near_zero_pair_fraction"], 0.0
        )
        self.assertLessEqual(
            result["foreground_weighted_near_zero_pair_fraction"], 1.0
        )
        self.assertGreater(result["foreground_weighted_mean_inverse_denominator"], 0)

    def test_normalized_energy_outer_product_identifies_patch_mass(self):
        mass = np.array([[0.7, 0.3, 0.0, 0.0], [0.2, 0.3, 0.1, 0.4]])

        result = structural_descriptors(mass, np.zeros_like(mass))
        recovered = result.energy_outer.reshape(2, 4, 4).sum(axis=2)

        np.testing.assert_allclose(recovered, mass, atol=1e-8)

    def test_pair_ratios_drop_common_orientation_scale_and_report_local_sensitivity(self):
        mass = np.array([[0.6, 0.4, 0.0]])
        orientation = np.array([[-0.7, 0.35, 0.0]])

        scale_error = ratio_common_scale_error(
            mass, orientation, scale=0.5, eps=1e-12
        )
        amplification = ratio_perturbation_amplification(
            mass, orientation, perturbation_std=1e-4
        )

        self.assertLess(scale_error, 1e-8)
        self.assertTrue(np.isfinite(amplification))
        self.assertGreaterEqual(amplification, 0.0)


if __name__ == "__main__":
    unittest.main()
