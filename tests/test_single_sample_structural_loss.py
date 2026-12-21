import unittest

import torch

from structural_learning.loss import SingleSampleStructuralLoss


class SingleSampleStructuralLossTests(unittest.TestCase):
    def setUp(self):
        self.loss_fn = SingleSampleStructuralLoss()

    @staticmethod
    def blank_image():
        return torch.zeros(1, 1, 28, 28)

    @staticmethod
    def logits(batch_size=1, block_count=49):
        return (
            torch.zeros(batch_size, block_count, requires_grad=True),
            torch.zeros(batch_size, block_count, requires_grad=True),
        )

    def test_loss_is_finite_and_backpropagates(self):
        image = self.blank_image()
        image[:, :, 8:20, 13:15] = 1
        energy_logits, orientation_logits = self.logits()

        loss = self.loss_fn(image, energy_logits, orientation_logits)
        loss.backward()

        self.assertTrue(torch.isfinite(loss).item())
        self.assertIsNotNone(energy_logits.grad)
        self.assertIsNotNone(orientation_logits.grad)
        self.assertTrue(torch.isfinite(energy_logits.grad).all().item())
        self.assertTrue(torch.isfinite(orientation_logits.grad).all().item())

    def test_blank_images_are_ignored_when_batch_has_foreground(self):
        blank = self.blank_image()
        ink = self.blank_image()
        ink[:, :, 10:18, 12:16] = 1
        energy_logits, orientation_logits = self.logits(batch_size=2)

        mixed_loss = self.loss_fn(
            torch.cat((blank, ink)),
            energy_logits,
            orientation_logits,
        )
        single_loss = self.loss_fn(
            ink,
            energy_logits[1:],
            orientation_logits[1:],
        )

        torch.testing.assert_close(mixed_loss, single_loss)

    def test_all_blank_batch_has_explicit_error(self):
        energy_logits, orientation_logits = self.logits()
        with self.assertRaisesRegex(ValueError, "no positive image intensity"):
            self.loss_fn(self.blank_image(), energy_logits, orientation_logits)

    def test_constant_nonblank_image_is_a_zero_loss_solution(self):
        image = torch.full((1, 1, 28, 28), 0.5)
        energy_logits, orientation_logits = self.logits()

        loss = self.loss_fn(image, energy_logits, orientation_logits)
        mass, orientation, valid = self.loss_fn._targets(image)

        self.assertTrue(valid.item())
        torch.testing.assert_close(mass, torch.full_like(mass, 1 / 49))
        torch.testing.assert_close(orientation, torch.zeros_like(orientation))
        torch.testing.assert_close(loss, torch.tensor(0.0), atol=1e-10, rtol=0)

    def test_rgb_luminance_targets_match_grayscale_at_8_by_8_grid(self):
        torch.manual_seed(3)
        rgb = torch.rand(2, 3, 32, 32)
        luminance = (
            0.299 * rgb[:, 0]
            + 0.587 * rgb[:, 1]
            + 0.114 * rgb[:, 2]
        )
        energy_logits, orientation_logits = self.logits(2, 64)
        loss_fn = SingleSampleStructuralLoss(grid_size=8)

        rgb_loss = loss_fn(rgb, energy_logits, orientation_logits)
        luminance_loss = loss_fn(luminance, energy_logits, orientation_logits)

        torch.testing.assert_close(rgb_loss, luminance_loss)

    def test_target_mass_and_orientation_match_mnist_stroke_directions(self):
        vertical = self.blank_image()
        vertical[:, :, :, 13:15] = 1
        horizontal = self.blank_image()
        horizontal[:, :, 13:15, :] = 1

        vertical_mass, vertical_orientation, vertical_valid = self.loss_fn._targets(
            vertical[:, 0]
        )
        horizontal_mass, horizontal_orientation, horizontal_valid = (
            self.loss_fn._targets(horizontal[:, 0])
        )

        self.assertTrue(vertical_valid.item())
        self.assertTrue(horizontal_valid.item())
        torch.testing.assert_close(vertical_mass.sum(), torch.tensor(1.0))
        torch.testing.assert_close(horizontal_mass.sum(), torch.tensor(1.0))
        self.assertTrue((vertical_mass.reshape(7, 7)[:, 3] > 0).all().item())
        self.assertEqual(torch.count_nonzero(vertical_mass.reshape(7, 7)).item(), 7)
        self.assertTrue((vertical_orientation.reshape(7, 7)[:, 3] > 0.99).all().item())
        self.assertTrue((horizontal_orientation.reshape(7, 7)[3, :] < -0.99).all().item())

    def test_nonblank_samples_are_not_compared_with_each_other(self):
        first = self.blank_image()
        first[:, :, 8:20, 13:15] = 1
        second = self.blank_image()
        second[:, :, 13:15, 8:20] = 1
        energy_logits, orientation_logits = self.logits(batch_size=2)

        batch_loss = self.loss_fn(
            torch.cat((first, second)),
            energy_logits,
            orientation_logits,
        )
        individual_mean = torch.stack(
            (
                self.loss_fn(first, energy_logits[:1], orientation_logits[:1]),
                self.loss_fn(second, energy_logits[1:], orientation_logits[1:]),
            )
        ).mean()

        torch.testing.assert_close(batch_loss, individual_mean)

    def test_non_square_or_non_divisible_input_is_rejected(self):
        energy_logits, orientation_logits = self.logits()
        with self.assertRaisesRegex(ValueError, "multiples of 7"):
            self.loss_fn(
                torch.ones(1, 1, 28, 29),
                energy_logits,
                orientation_logits,
            )

    def test_bad_output_shape_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "shape \\[B, 49\\]"):
            self.loss_fn(
                self.blank_image(),
                torch.zeros(1, 48),
                torch.zeros(1, 49),
            )


if __name__ == "__main__":
    unittest.main()
