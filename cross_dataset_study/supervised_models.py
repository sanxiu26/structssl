"""Dataset-specific supervised classifier architectures."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor, nn

from structural_learning.model import MNISTStructuralEncoder


class MNISTClassifier(nn.Module):
    """A compact convolutional classifier for native 28x28 MNIST images."""

    ARCHITECTURE = "conv32-pool-conv64-pool-fc128"

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        if num_classes < 2:
            raise ValueError("num_classes must be at least two")
        self.num_classes = num_classes
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Dropout2d(p=0.1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(128, num_classes),
        )

    def forward_features(self, images: Tensor) -> Tensor:
        if images.ndim != 4 or images.shape[1:] != (1, 28, 28):
            raise ValueError("MNISTClassifier expects [N, 1, 28, 28] input")
        return self.classifier[:3](self.features(images))

    def classify_features(self, features: Tensor) -> Tensor:
        if features.ndim != 2 or features.shape[1] != 128:
            raise ValueError("MNISTClassifier expects 128-dimensional features")
        return self.classifier[3:](features)

    def forward(self, images: Tensor) -> Tensor:
        return self.classify_features(self.forward_features(images))


class MNISTMatchedBackboneClassifier(nn.Module):
    """Supervised MNIST head on the structural encoder's exact conv backbone."""

    ARCHITECTURE = "structural-compact-backbone-linear"

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        if num_classes < 2:
            raise ValueError("num_classes must be at least two")
        structural_encoder = MNISTStructuralEncoder(architecture="compact")
        self.encoder = structural_encoder.encoder
        self.num_classes = num_classes
        self.classifier = nn.Linear(32 * 7 * 7, num_classes)

    def forward_features(self, images: Tensor) -> Tensor:
        if images.ndim != 4 or images.shape[1:] != (1, 28, 28):
            raise ValueError(
                "MNISTMatchedBackboneClassifier expects [N, 1, 28, 28] input"
            )
        features = self.encoder(images)
        if features.shape[1:] != (32, 7, 7):
            raise ValueError(
                "structural convolutional backbone returned an invalid shape"
            )
        return features.flatten(start_dim=1)

    def forward(self, images: Tensor) -> Tensor:
        return self.classifier(self.forward_features(images))


def save_mnist_checkpoint(
    path: Path,
    model: MNISTClassifier,
    metadata: dict[str, object],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format_version": 1,
            "model_class": "MNISTClassifier",
            "architecture": model.ARCHITECTURE,
            "model_config": {"num_classes": model.num_classes},
            "model_state_dict": model.state_dict(),
            "metadata": metadata,
        },
        path,
    )


def save_matched_backbone_checkpoint(
    path: Path,
    model: MNISTMatchedBackboneClassifier,
    metadata: dict[str, object],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format_version": 1,
            "model_class": "MNISTMatchedBackboneClassifier",
            "architecture": model.ARCHITECTURE,
            "model_config": {"num_classes": model.num_classes},
            "model_state_dict": model.state_dict(),
            "metadata": metadata,
        },
        path,
    )


def load_matched_backbone_checkpoint(
    path: Path,
) -> tuple[MNISTMatchedBackboneClassifier, dict[str, object]]:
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
        checkpoint["model_class"] != "MNISTMatchedBackboneClassifier"
        or checkpoint["architecture"] != MNISTMatchedBackboneClassifier.ARCHITECTURE
    ):
        raise ValueError(f"checkpoint architecture mismatch: {path}")
    config = checkpoint["model_config"]
    metadata = checkpoint["metadata"]
    if not isinstance(config, dict) or not isinstance(metadata, dict):
        raise ValueError("checkpoint config and metadata must be mappings")
    model = MNISTMatchedBackboneClassifier(**config)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model, metadata


def load_mnist_checkpoint(
    path: Path,
) -> tuple[MNISTClassifier, dict[str, object]]:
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
    if checkpoint["model_class"] != "MNISTClassifier":
        raise ValueError(f"unexpected checkpoint model class: {path}")
    if checkpoint["architecture"] != MNISTClassifier.ARCHITECTURE:
        raise ValueError(f"unsupported MNIST classifier architecture: {path}")
    config = checkpoint["model_config"]
    metadata = checkpoint["metadata"]
    if not isinstance(config, dict) or not isinstance(metadata, dict):
        raise ValueError("checkpoint config and metadata must be mappings")
    model = MNISTClassifier(**config)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model, metadata
