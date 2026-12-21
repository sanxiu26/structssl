"""A label-free structural loss for grayscale or RGB images.

The loss compares each image independently. Images are assumed to contain
nonnegative intensity and are divided into a configurable square grid. RGB
targets are computed from luminance; RGB inputs remain available to the model.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _validate_positive_finite(name: str, value: float) -> None:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")


class SingleSampleStructuralLoss(nn.Module):
    """Structural objective for independent grayscale or RGB images.

    Args:
        lambda_energy: Weight of the energy outer-product loss.
        lambda_peaks: Weight of the foreground-weighted peak/valley loss.
        lambda_relations: Weight of the foreground-weighted pair-relation loss.
        temperature: Positive temperature used for peak and valley distributions.
        eps: Positive numerical stabilizer for normalization and pair ratios.
        grid_size: Number of cells along each image dimension.

    ``images`` must have shape ``[B, H, W]``, ``[B, 1, H, W]`` or
    ``[B, 3, H, W]`` with dimensions divisible by ``grid_size``, and
    floating-point values in [0, 1]. RGB target statistics use luminance.
    Both logits tensors must have shape ``[B, grid_size ** 2]``. Blank images
    are ignored when other images in the batch are nonblank; an all-blank
    batch raises ValueError.
    """

    def __init__(
        self,
        lambda_energy: float = 1.0,
        lambda_peaks: float = 1.0,
        lambda_relations: float = 1.0,
        temperature: float = 0.25,
        eps: float = 1e-8,
        grid_size: int = 7,
    ) -> None:
        super().__init__()
        if (
            isinstance(grid_size, bool)
            or not isinstance(grid_size, int)
            or grid_size < 2
        ):
            raise ValueError("grid_size must be an integer greater than one")
        for name, value in (
            ("lambda_energy", lambda_energy),
            ("lambda_peaks", lambda_peaks),
            ("lambda_relations", lambda_relations),
        ):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a nonnegative finite number")
        _validate_positive_finite("temperature", temperature)
        _validate_positive_finite("eps", eps)

        pair_indices = torch.triu_indices(
            grid_size * grid_size, grid_size * grid_size, offset=1
        )
        self.register_buffer("_pair_first", pair_indices[0], persistent=False)
        self.register_buffer("_pair_second", pair_indices[1], persistent=False)

        self.grid_size = grid_size
        self.block_count = grid_size * grid_size
        self.lambda_energy = lambda_energy
        self.lambda_peaks = lambda_peaks
        self.lambda_relations = lambda_relations
        self.temperature = temperature
        self.eps = eps

    def forward(
        self,
        images: Tensor,
        energy_logits: Tensor,
        orientation_logits: Tensor,
    ) -> Tensor:
        if images.ndim == 4:
            if images.shape[1] not in (1, 3):
                raise ValueError(
                    "images must have one grayscale or three RGB channels"
                )
        elif images.ndim != 3:
            raise ValueError(
                "images must have shape [B, H, W], [B, 1, H, W] or [B, 3, H, W]"
            )
        if images.shape[0] == 0:
            raise ValueError("images batch must not be empty")
        height, width = images.shape[-2:]
        if (
            height == 0
            or width == 0
            or height % self.grid_size
            or width % self.grid_size
        ):
            raise ValueError(
                f"image height and width must be positive multiples of {self.grid_size}"
            )
        if not images.is_floating_point():
            raise ValueError("images must use a floating-point dtype")
        if not torch.isfinite(images).all().item():
            raise ValueError("images must contain only finite values")
        if ((images < 0) | (images > 1)).any().item():
            raise ValueError("images must have pixel values in [0, 1]")

        batch_size = images.shape[0]
        for name, logits in (
            ("energy_logits", energy_logits),
            ("orientation_logits", orientation_logits),
        ):
            if logits.shape != (batch_size, self.block_count):
                raise ValueError(
                    f"{name} must have shape [B, {self.block_count}]"
                )
            if not logits.is_floating_point():
                raise ValueError(f"{name} must use a floating-point dtype")
            if not torch.isfinite(logits).all().item():
                raise ValueError(f"{name} must contain only finite values")
        if energy_logits.device != orientation_logits.device:
            raise ValueError("both logits tensors must be on the same device")
        if images.device != energy_logits.device:
            raise ValueError("images and logits must be on the same device")

        work_dtype = (
            torch.float32
            if energy_logits.dtype in (torch.float16, torch.bfloat16)
            or orientation_logits.dtype in (torch.float16, torch.bfloat16)
            else energy_logits.dtype
        )
        images = images.detach().to(dtype=work_dtype)
        energy_logits = energy_logits.to(dtype=work_dtype)
        orientation_logits = orientation_logits.to(dtype=work_dtype)

        target_mass, target_orientation, valid = self._targets(images)
        if not valid.any().item():
            raise ValueError("batch contains no positive image intensity")

        target_mass = target_mass[valid]
        target_orientation = target_orientation[valid]
        predicted_mass = F.softmax(energy_logits[valid], dim=-1)
        predicted_orientation = torch.tanh(orientation_logits[valid])

        energy_loss = self._energy_loss(predicted_mass, target_mass)
        peak_loss = self._peak_loss(
            predicted_mass, predicted_orientation, target_mass, target_orientation
        )
        relation_loss = self._relation_loss(
            predicted_mass, predicted_orientation, target_mass, target_orientation
        )

        return (
            self.lambda_energy * energy_loss
            + self.lambda_peaks * peak_loss
            + self.lambda_relations * relation_loss
        )

    def _targets(self, images: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        if images.ndim == 4:
            if images.shape[1] == 1:
                images = images[:, 0]
            elif images.shape[1] == 3:
                red, green, blue = images.unbind(dim=1)
                images = 0.299 * red + 0.587 * green + 0.114 * blue
            else:
                raise ValueError("images must have one grayscale or three RGB channels")

        batch_size, height, width = images.shape
        block_height = height // self.grid_size
        block_width = width // self.grid_size

        intensity = images
        energy = intensity.reshape(
            batch_size, self.grid_size, block_height, self.grid_size, block_width
        ).sum(dim=(2, 4))
        total_energy = energy.sum(dim=(1, 2))
        valid = total_energy > self.eps
        mass = energy.reshape(batch_size, self.block_count) / (
            total_energy[:, None] + self.eps
        )

        horizontal = F.pad((images[..., 1:] - images[..., :-1]).abs(), (0, 1))
        vertical = F.pad(
            (images[..., 1:, :] - images[..., :-1, :]).abs(), (0, 0, 0, 1)
        )
        grad_x = horizontal.reshape(
            batch_size, self.grid_size, block_height, self.grid_size, block_width
        ).sum(dim=(2, 4))
        grad_y = vertical.reshape(
            batch_size, self.grid_size, block_height, self.grid_size, block_width
        ).sum(dim=(2, 4))
        grad_x = grad_x.reshape(batch_size, self.block_count)
        grad_y = grad_y.reshape(batch_size, self.block_count)
        orientation = (grad_x - grad_y) / (grad_x + grad_y + self.eps)

        return mass, orientation, valid

    @staticmethod
    def _energy_loss(predicted_mass: Tensor, target_mass: Tensor) -> Tensor:
        predicted_outer = predicted_mass.unsqueeze(2) * predicted_mass.unsqueeze(1)
        target_outer = target_mass.unsqueeze(2) * target_mass.unsqueeze(1)
        return (predicted_outer - target_outer).square().sum(dim=(1, 2)).mean()

    def _peak_loss(
        self,
        predicted_mass: Tensor,
        predicted_orientation: Tensor,
        target_mass: Tensor,
        target_orientation: Tensor,
    ) -> Tensor:
        predicted_peaks = self._tilted_distributions(
            predicted_mass, predicted_orientation
        )
        target_peaks = self._tilted_distributions(target_mass, target_orientation)
        return (predicted_peaks - target_peaks).square().sum(dim=-1).mean()

    def _tilted_distributions(self, mass: Tensor, orientation: Tensor) -> Tensor:
        log_mass = torch.where(mass > 0, mass.log(), -torch.inf)
        scaled_orientation = orientation / self.temperature
        positive = F.softmax(log_mass + scaled_orientation, dim=-1)
        negative = F.softmax(log_mass - scaled_orientation, dim=-1)
        return torch.stack((positive, negative), dim=1)

    def _relation_loss(
        self,
        predicted_mass: Tensor,
        predicted_orientation: Tensor,
        target_mass: Tensor,
        target_orientation: Tensor,
    ) -> Tensor:
        first = self._pair_first.to(device=predicted_mass.device)
        second = self._pair_second.to(device=predicted_mass.device)
        pred_first = predicted_orientation[:, first]
        pred_second = predicted_orientation[:, second]
        target_first = target_orientation[:, first]
        target_second = target_orientation[:, second]

        pred_denominator = pred_first.abs() + pred_second.abs() + self.eps
        target_denominator = target_first.abs() + target_second.abs() + self.eps
        pred_difference = (pred_first - pred_second) / pred_denominator
        pred_cancellation = (pred_first + pred_second) / pred_denominator
        target_difference = (target_first - target_second) / target_denominator
        target_cancellation = (target_first + target_second) / target_denominator

        pair_loss = 0.5 * (
            (pred_difference - target_difference).square()
            + (pred_cancellation - target_cancellation).square()
        )
        pair_weights = target_mass[:, first] + target_mass[:, second]
        pair_weights = pair_weights / pair_weights.sum(dim=-1, keepdim=True)
        per_image_loss = (pair_weights * pair_loss).sum(dim=-1)
        return per_image_loss.mean()
