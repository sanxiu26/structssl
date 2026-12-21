"""SVHN wide classifier and matched structural encoder."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor, nn

from structural_learning.model import MNISTStructuralEncoder


class SVHNMatchedClassifier(nn.Module):
    """Supervised SVHN classifier using the screened wide 32-64-64 backbone."""

    ARCHITECTURE = "svhn-wide-32-64-64-linear-grid8"
    FEATURE_DIMENSIONS = 64 * 8 * 8

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        if num_classes < 2:
            raise ValueError("num_classes must be at least two")
        encoder = MNISTStructuralEncoder(
            input_channels=3, grid_size=8, architecture="wide"
        )
        self.backbone = encoder.encoder
        self.num_classes = num_classes
        self.classifier = nn.Linear(self.FEATURE_DIMENSIONS, num_classes)

    def forward_features(self, images: Tensor) -> Tensor:
        if images.ndim != 4 or images.shape[1:] != (3, 32, 32):
            raise ValueError("SVHN classifier expects [N, 3, 32, 32] input")
        features = self.backbone(images)
        if features.shape[1:] != (64, 8, 8):
            raise ValueError("SVHN wide backbone returned an invalid shape")
        return features.flatten(start_dim=1)

    def classify_features(self, features: Tensor) -> Tensor:
        if features.ndim != 2 or features.shape[1] != self.FEATURE_DIMENSIONS:
            raise ValueError("SVHN classifier expects 4096-dimensional features")
        return self.classifier(features)

    def forward(self, images: Tensor) -> Tensor:
        return self.classify_features(self.forward_features(images))


class SVHNStructuralEncoder(MNISTStructuralEncoder):
    """RGB structural encoder using the screened wide SVHN backbone."""

    ARCHITECTURE = "svhn-wide-32-64-64-structural-grid8"

    def __init__(self) -> None:
        super().__init__(input_channels=3, grid_size=8, architecture="wide")


def save_svhn_checkpoint(
    path: Path,
    model: SVHNMatchedClassifier | SVHNStructuralEncoder,
    metadata: dict[str, object],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(model, SVHNMatchedClassifier):
        model_class = "SVHNMatchedClassifier"
        model_config = {"num_classes": model.num_classes}
        architecture = model.ARCHITECTURE
    elif isinstance(model, SVHNStructuralEncoder):
        model_class = "SVHNStructuralEncoder"
        model_config = {}
        architecture = model.ARCHITECTURE
    else:
        raise TypeError(f"unsupported SVHN checkpoint model: {type(model).__name__}")
    torch.save(
        {
            "format_version": 1,
            "model_class": model_class,
            "architecture": architecture,
            "model_config": model_config,
            "model_state_dict": model.state_dict(),
            "metadata": metadata,
        },
        path,
    )


def load_svhn_checkpoint(
    path: Path,
) -> tuple[SVHNMatchedClassifier | SVHNStructuralEncoder, dict[str, object]]:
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
    model_class = checkpoint["model_class"]
    architecture = checkpoint["architecture"]
    config = checkpoint["model_config"]
    metadata = checkpoint["metadata"]
    if not isinstance(config, dict) or not isinstance(metadata, dict):
        raise ValueError("checkpoint config and metadata must be mappings")
    if (
        model_class == "SVHNMatchedClassifier"
        and architecture == SVHNMatchedClassifier.ARCHITECTURE
    ):
        model: SVHNMatchedClassifier | SVHNStructuralEncoder = (
            SVHNMatchedClassifier(**config)
        )
    elif (
        model_class == "SVHNStructuralEncoder"
        and architecture == SVHNStructuralEncoder.ARCHITECTURE
    ):
        if config:
            raise ValueError("structural SVHN checkpoint config must be empty")
        model = SVHNStructuralEncoder()
    else:
        raise ValueError(f"checkpoint architecture mismatch: {path}")
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model, metadata
