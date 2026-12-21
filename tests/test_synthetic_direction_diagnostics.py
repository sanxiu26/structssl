import unittest

import numpy as np
import torch

from cross_dataset_study.diagnose_synthetic_directions import (
    _evaluate,
    _make_patterns,
)
from structural_learning.loss import SingleSampleStructuralLoss


class SyntheticDirectionDiagnosticsTests(unittest.TestCase):
    def test_pattern_targets_distinguish_vertical_and_horizontal_stripes(self) -> None:
        images, families = _make_patterns(grid_size=7)
        objective = SingleSampleStructuralLoss(grid_size=7)
        _, orientations, valid = objective._targets(torch.from_numpy(images[:, None]))
        self.assertTrue(valid.all())

        vertical = orientations[families == "vertical"].mean().item()
        horizontal = orientations[families == "horizontal"].mean().item()
        self.assertGreater(vertical, 0.9)
        self.assertLess(horizontal, -0.9)
        self.assertEqual(images.shape[0], 64)

    def test_evaluator_reports_correct_sign_for_known_orientation(self) -> None:
        class DirectionModel(torch.nn.Module):
            input_channels = 1
            grid_size = 7

            def forward(self, inputs: torch.Tensor):
                energy_logits = torch.zeros((inputs.shape[0], 49))
                orientation_logits = torch.full((inputs.shape[0], 49), 0.5)
                return energy_logits, orientation_logits, None

        images, families = _make_patterns(grid_size=7)
        rows = _evaluate(DirectionModel(), images, families)
        vertical, horizontal = rows[0], rows[1]

        self.assertEqual(vertical["sign_accuracy_when_target_active"], 1.0)
        self.assertEqual(horizontal["sign_accuracy_when_target_active"], 0.0)


if __name__ == "__main__":
    unittest.main()
