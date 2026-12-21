"""USPS classifier using the best-performing screened wide backbone."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor, nn

from structural_learning.model import MNISTStructuralEncoder


class USPSMatchedBackboneClassifier(nn.Module):
    """Supervised classifier on the wide structural encoder backbone."""

    ARCHITECTURE = "usps-wide-32-64-64-linear"
    GRID_SIZE = 4
    FEATURE_DIMENSIONS = 64 * GRID_SIZE * GRID_SIZE

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        if num_classes < 2:
            raise ValueError("num_classes must be at least two")
        encoder = MNISTStructuralEncoder(
            grid_size=self.GRID_SIZE, architecture="wide"
        )
        self.encoder = encoder.encoder
        self.num_classes = num_classes
        self.classifier = nn.Linear(self.FEATURE_DIMENSIONS, num_classes)

    def forward_features(self, images: Tensor) -> Tensor:
        if images.ndim != 4 or images.shape[1:] != (1, 16, 16):
            raise ValueError(
                "USPSMatchedBackboneClassifier expects [N, 1, 16, 16] input"
            )
        features = self.encoder(images)
        if features.shape[1:] != (64, self.GRID_SIZE, self.GRID_SIZE):
            raise ValueError("wide structural backbone returned an invalid shape")
        return features.flatten(start_dim=1)

    def forward(self, images: Tensor) -> Tensor:
        return self.classifier(self.forward_features(images))


def save_usps_checkpoint(
    path: Path,
    model: USPSMatchedBackboneClassifier,
    metadata: dict[str, object],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format_version": 1,
            "model_class": "USPSMatchedBackboneClassifier",
            "architecture": model.ARCHITECTURE,
            "model_config": {"num_classes": model.num_classes},
            "model_state_dict": model.state_dict(),
            "metadata": metadata,
        },
        path,
    )


def load_usps_checkpoint(
    path: Path,
) -> tuple[USPSMatchedBackboneClassifier, dict[str, object]]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    required = {
        "format_version",
        "model_class",
        "architecture",
        "model_config",
        "model_state_dict",
        "metadata",
    }
    if not isinstance(checkpoint, dict) or not required.issubset(checkpoint):
        raise ValueError(f"checkpoint has an invalid structure: {path}")
    if checkpoint["format_version"] != 1:
        raise ValueError(
            f"unsupported checkpoint format: {checkpoint['format_version']}"
        )
    if (
        checkpoint["model_class"] != "USPSMatchedBackboneClassifier"
        or checkpoint["architecture"] != USPSMatchedBackboneClassifier.ARCHITECTURE
    ):
        raise ValueError(f"checkpoint architecture mismatch: {path}")
    config = checkpoint["model_config"]
    metadata = checkpoint["metadata"]
    if not isinstance(config, dict) or not isinstance(metadata, dict):
        raise ValueError("checkpoint config and metadata must be mappings")
    model = USPSMatchedBackboneClassifier(**config)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model, metadata
