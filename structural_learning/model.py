"""Convolutional encoder and per-cell prediction heads."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor, nn


class MNISTStructuralEncoder(nn.Module):
    ARCHITECTURES = {
        "compact": (16, 32, 32),
        "wide": (32, 64, 64),
        "deep": (16, 32, 32, 32, 32),
    }

    def __init__(
        self,
        input_channels: int = 1,
        grid_size: int = 7,
        architecture: str = "compact",
    ) -> None:
        super().__init__()
        if input_channels not in (1, 3):
            raise ValueError("input_channels must be 1 or 3")
        if (
            isinstance(grid_size, bool)
            or not isinstance(grid_size, int)
            or grid_size < 2
        ):
            raise ValueError("grid_size must be an integer greater than one")
        if architecture not in self.ARCHITECTURES:
            raise ValueError(
                f"architecture must be one of {tuple(self.ARCHITECTURES)}"
            )
        self.input_channels = input_channels
        self.grid_size = grid_size
        self.architecture = architecture
        channels = self.ARCHITECTURES[architecture]
        layers = []
        input_width = input_channels
        for index, output_width in enumerate(channels):
            stride = 2 if index in (1, 2) else 1
            layers.extend(
                (
                    nn.Conv2d(
                        input_width,
                        output_width,
                        kernel_size=3,
                        stride=stride,
                        padding=1,
                    ),
                    nn.ReLU(),
                )
            )
            input_width = output_width
        self.encoder = nn.Sequential(*layers)
        feature_channels = channels[-1]
        self.energy_head = nn.Linear(feature_channels, 1)
        self.orientation_head = nn.Linear(feature_channels, 1)

    def forward(self, images: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        features = self.encoder(images)
        if features.shape[-2:] != (self.grid_size, self.grid_size):
            raise ValueError(
                f"encoder output must have spatial shape "
                f"[{self.grid_size}, {self.grid_size}]"
            )
        block_count = self.grid_size * self.grid_size
        feature_channels = self.ARCHITECTURES[self.architecture][-1]
        per_block = features.permute(0, 2, 3, 1).reshape(
            images.shape[0], block_count, feature_channels
        )
        energy_logits = self.energy_head(per_block).squeeze(-1)
        orientation_logits = self.orientation_head(per_block).squeeze(-1)
        return energy_logits, orientation_logits, features


def save_checkpoint(
    path: Path,
    model: MNISTStructuralEncoder,
    metadata: dict[str, object] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format_version": 1,
            "model_config": {
                "input_channels": model.input_channels,
                "grid_size": model.grid_size,
                "architecture": model.architecture,
            },
            "model_state_dict": model.state_dict(),
            "metadata": metadata or {},
        },
        path,
    )


def load_checkpoint(
    path: Path, map_location: str | torch.device = "cpu"
) -> tuple[MNISTStructuralEncoder, dict[str, object]]:
    checkpoint = torch.load(path, map_location=map_location, weights_only=True)
    required = {"format_version", "model_config", "model_state_dict", "metadata"}
    if not isinstance(checkpoint, dict) or not required.issubset(checkpoint):
        raise ValueError(f"checkpoint has an invalid structure: {path}")
    if checkpoint["format_version"] != 1:
        raise ValueError(
            f"unsupported checkpoint format: {checkpoint['format_version']}"
        )
    config = checkpoint["model_config"]
    if not isinstance(config, dict):
        raise ValueError("checkpoint model_config must be a mapping")
    model = MNISTStructuralEncoder(**config)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    metadata = checkpoint["metadata"]
    if not isinstance(metadata, dict):
        raise ValueError("checkpoint metadata must be a mapping")
    return model, metadata
