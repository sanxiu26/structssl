from __future__ import annotations

import unittest

import numpy as np

from cross_dataset_study.diagnose_saved_predictions import loss_components


class SavedPredictionDiagnosticsTests(unittest.TestCase):
    def test_components_sum_to_total_and_constant_prediction_is_not_assumed_zero(self):
        target_mass = np.array([[0.75, 0.25]], dtype=np.float64)
        target_orientation = np.array([[0.5, -0.5]], dtype=np.float64)
        predicted_mass = np.array([[0.5, 0.5]], dtype=np.float64)
        predicted_orientation = np.zeros_like(target_orientation)

        result = loss_components(
            target_mass,
            target_orientation,
            predicted_mass,
            predicted_orientation,
        )

        self.assertAlmostEqual(
            result["total_loss"],
            result["energy_loss"] + result["peak_loss"] + result["relation_loss"],
        )
        self.assertGreater(result["total_loss"], 0.0)

    def test_rejects_non_normalized_mass(self):
        mass = np.array([[0.8, 0.8]], dtype=np.float64)
        orientation = np.zeros_like(mass)

        with self.assertRaisesRegex(ValueError, "sum to one"):
            loss_components(mass, orientation, mass, orientation)


if __name__ == "__main__":
    unittest.main()
