import unittest

import numpy as np

from cross_dataset_study.compare_hog_matched import (
    REGULARIZATION_VALUES,
    _fit_and_score,
)


class MatchedHogComparisonTests(unittest.TestCase):
    def test_linear_svm_selects_regularization_on_validation_data(self) -> None:
        generator = np.random.default_rng(17)
        centers = np.array([[-2.0, 0.0], [2.0, 0.0], [0.0, 2.0]])
        train_labels = np.repeat(np.arange(3), 40)
        validation_labels = np.repeat(np.arange(3), 10)
        test_labels = validation_labels.copy()
        train_features = np.vstack(
            [generator.normal(center, 0.4, size=(40, 2)) for center in centers]
        )
        validation_features = np.vstack(
            [generator.normal(center, 0.4, size=(10, 2)) for center in centers]
        )
        test_features = validation_features.copy()

        selected_c, iterations, converged, validation_accuracy, test_accuracy = (
            _fit_and_score(
                train_features,
                train_labels,
                validation_features,
                validation_labels,
                test_features,
                test_labels,
                seed=17,
            )
        )

        self.assertIn(selected_c, REGULARIZATION_VALUES)
        self.assertGreater(iterations, 0)
        self.assertIsInstance(converged, bool)
        self.assertGreaterEqual(validation_accuracy, 0.95)
        self.assertGreaterEqual(test_accuracy, 0.95)


if __name__ == "__main__":
    unittest.main()
