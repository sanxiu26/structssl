"""Quantify structural descriptors and their association with class labels."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
import torch

from structural_learning.train_mnist import train_linear_probe

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class StructuralDescriptors:
    energy_outer: FloatArray
    positive_peak: FloatArray
    negative_peak: FloatArray
    relative_difference: FloatArray
    cancellation: FloatArray
    pair_weights: FloatArray
    pair_denominators: FloatArray


def image_structural_targets(
    images: NDArray,
    *,
    grid_size: int = 7,
    eps: float = 1e-8,
) -> tuple[FloatArray, FloatArray, NDArray[np.bool_]]:
    """Compute normalized patch mass and bounded orientation targets from images."""
    values = np.asarray(images, dtype=np.float64)
    if values.ndim == 3:
        values = values[:, None]
    if values.ndim != 4 or values.shape[1] not in (1, 3):
        raise ValueError("images must have shape [N,H,W] or [N,C,H,W] for C in {1,3}")
    if values.shape[0] == 0 or values.shape[2] == 0 or values.shape[3] == 0:
        raise ValueError("images must have non-empty batch and spatial dimensions")
    if not np.isfinite(values).all() or np.any(values < 0) or np.any(values > 1):
        raise ValueError("images must be finite and in [0, 1]")
    if (
        isinstance(grid_size, bool)
        or not isinstance(grid_size, int)
        or grid_size < 2
        or values.shape[2] % grid_size
        or values.shape[3] % grid_size
    ):
        raise ValueError("image dimensions must be divisible by grid_size >= 2")
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be positive and finite")

    if values.shape[1] == 3:
        values = (
            0.299 * values[:, 0]
            + 0.587 * values[:, 1]
            + 0.114 * values[:, 2]
        )
    else:
        values = values[:, 0]
    count, height, width = values.shape
    block_height, block_width = height // grid_size, width // grid_size

    def pool_blocks(field: FloatArray) -> FloatArray:
        return field.reshape(
            count, grid_size, block_height, grid_size, block_width
        ).sum(axis=(2, 4)).reshape(count, grid_size * grid_size)

    energy = pool_blocks(values)
    totals = energy.sum(axis=1, keepdims=True)
    valid = totals[:, 0] > eps
    mass = np.divide(energy, totals + eps, out=np.zeros_like(energy), where=valid[:, None])
    horizontal = np.pad(
        np.abs(values[:, :, 1:] - values[:, :, :-1]),
        ((0, 0), (0, 0), (0, 1)),
    )
    vertical = np.pad(
        np.abs(values[:, 1:, :] - values[:, :-1, :]),
        ((0, 0), (0, 1), (0, 0)),
    )
    gradient_x = pool_blocks(horizontal)
    gradient_y = pool_blocks(vertical)
    orientation = (gradient_x - gradient_y) / (gradient_x + gradient_y + eps)
    return mass, orientation, valid


def _validate_matrix(name: str, values: NDArray, columns: int | None = None) -> FloatArray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2 or array.shape[0] == 0:
        raise ValueError(f"{name} must be a non-empty 2-D array")
    if columns is not None and array.shape[1] != columns:
        raise ValueError(f"{name} must have {columns} columns")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


def structural_descriptors(
    mass: NDArray,
    orientation: NDArray,
    *,
    temperature: float = 0.25,
    eps: float = 1e-8,
) -> StructuralDescriptors:
    """Derive the loss's outer-product, peak/valley, and pair-ratio features."""
    mass_array = _validate_matrix("mass", mass)
    orientation_array = _validate_matrix(
        "orientation", orientation, mass_array.shape[1]
    )
    if mass_array.shape[0] != orientation_array.shape[0]:
        raise ValueError("mass and orientation must have the same number of rows")
    if np.any(mass_array < 0):
        raise ValueError("mass values must be nonnegative")
    if np.any(orientation_array < -1) or np.any(orientation_array > 1):
        raise ValueError("orientation values must be in [-1, 1]")
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be positive and finite")
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be positive and finite")
    mass_sums = mass_array.sum(axis=1)
    if np.any(mass_sums <= eps):
        raise ValueError("each image must have positive foreground mass")
    mass_array = mass_array / mass_sums[:, None]

    energy_outer = np.einsum("bi,bj->bij", mass_array, mass_array)
    log_mass = np.full_like(mass_array, -np.inf)
    np.log(mass_array, out=log_mass, where=mass_array > 0)
    positive_logits = log_mass + orientation_array / temperature
    negative_logits = log_mass - orientation_array / temperature

    def softmax(logits: FloatArray) -> FloatArray:
        maxima = np.max(logits, axis=1, keepdims=True)
        exponentials = np.exp(logits - maxima)
        return exponentials / exponentials.sum(axis=1, keepdims=True)

    positive_peak = softmax(positive_logits)
    negative_peak = softmax(negative_logits)

    first, second = np.triu_indices(mass_array.shape[1], k=1)
    left = orientation_array[:, first]
    right = orientation_array[:, second]
    denominators = np.abs(left) + np.abs(right) + eps
    relative_difference = (left - right) / denominators
    cancellation = (left + right) / denominators
    pair_weights = mass_array[:, first] + mass_array[:, second]
    pair_weight_sums = pair_weights.sum(axis=1, keepdims=True)
    if np.any(pair_weight_sums <= eps):
        raise ValueError("each image must have positive pair foreground weight")
    pair_weights = pair_weights / pair_weight_sums

    return StructuralDescriptors(
        energy_outer=energy_outer.reshape(mass_array.shape[0], -1),
        positive_peak=positive_peak,
        negative_peak=negative_peak,
        relative_difference=relative_difference,
        cancellation=cancellation,
        pair_weights=pair_weights,
        pair_denominators=denominators,
    )


def between_class_variance_ratio(features: NDArray, labels: NDArray) -> float:
    """Return trace(S_between) / trace(S_total), in [0, 1] when defined."""
    values = _validate_matrix("features", features)
    targets = np.asarray(labels)
    if targets.ndim != 1 or targets.shape[0] != values.shape[0]:
        raise ValueError("labels must be one-dimensional and match feature rows")
    if not np.isfinite(targets).all():
        raise ValueError("labels must contain only finite values")
    overall_mean = values.mean(axis=0)
    total = np.square(values - overall_mean).sum()
    if total == 0:
        return 0.0
    between = 0.0
    for label in np.unique(targets):
        members = values[targets == label]
        between += members.shape[0] * np.square(members.mean(axis=0) - overall_mean).sum()
    return float(between / total)


def evaluate_frozen_features(
    train_features: NDArray,
    train_labels: NDArray,
    test_features: NDArray,
    test_labels: NDArray,
    *,
    seed: int = 17,
    neighbors: int = 5,
) -> dict[str, float]:
    """Evaluate embeddings with train-only probe fitting and train-set separation."""
    train = _validate_matrix("train_features", train_features)
    test = _validate_matrix("test_features", test_features, train.shape[1])
    train_y = np.asarray(train_labels)
    test_y = np.asarray(test_labels)
    if train_y.ndim != 1 or train_y.shape[0] != train.shape[0]:
        raise ValueError("train_labels must match train feature rows")
    if test_y.ndim != 1 or test_y.shape[0] != test.shape[0]:
        raise ValueError("test_labels must match test feature rows")
    if not np.isfinite(train_y).all() or not np.isfinite(test_y).all():
        raise ValueError("labels must contain only finite values")
    if neighbors < 1:
        raise ValueError("neighbors must be positive")
    if np.unique(train_y).size < 2:
        raise ValueError("train_labels must contain at least two classes")

    linear_accuracy = train_linear_probe(
        torch.from_numpy(train.astype(np.float32, copy=False)),
        torch.from_numpy(train_y.astype(np.int64, copy=False)),
        torch.from_numpy(test.astype(np.float32, copy=False)),
        torch.from_numpy(test_y.astype(np.int64, copy=False)),
        epochs=10,
        batch_size=256,
        seed=seed,
    )
    knn_neighbors = min(neighbors, train.shape[0])
    scaler = StandardScaler()
    scaled_train = scaler.fit_transform(train).astype(np.float32, copy=False)
    scaled_test = scaler.transform(test).astype(np.float32, copy=False)
    knn = KNeighborsClassifier(n_neighbors=knn_neighbors, n_jobs=1)
    knn.fit(scaled_train, train_y)
    return {
        "linear_probe_accuracy": float(linear_accuracy),
        "knn_accuracy": float(knn.score(scaled_test, test_y)),
        "train_between_class_variance_ratio": between_class_variance_ratio(
            train, train_y
        ),
    }


def denominator_sensitivity(
    mass: NDArray,
    orientation: NDArray,
    *,
    eps: float = 1e-8,
    near_zero_threshold: float = 1e-3,
) -> dict[str, float]:
    """Summarize foreground-weighted exposure to small pair denominators."""
    mass_array = _validate_matrix("mass", mass)
    values = _validate_matrix("orientation", orientation, mass_array.shape[1])
    if mass_array.shape[0] != values.shape[0]:
        raise ValueError("mass and orientation must have the same number of rows")
    if np.any(mass_array < 0):
        raise ValueError("mass values must be nonnegative")
    mass_sums = mass_array.sum(axis=1, keepdims=True)
    if np.any(mass_sums <= eps):
        raise ValueError("each image must have positive foreground mass")
    mass_array = mass_array / mass_sums
    if np.any(values < -1) or np.any(values > 1):
        raise ValueError("orientation values must be in [-1, 1]")
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be positive and finite")
    if not np.isfinite(near_zero_threshold) or near_zero_threshold <= 0:
        raise ValueError("near_zero_threshold must be positive and finite")
    first, second = np.triu_indices(values.shape[1], k=1)
    denominators = np.abs(values[:, first]) + np.abs(values[:, second]) + eps
    weights = mass_array[:, first] + mass_array[:, second]
    sums = weights.sum(axis=1, keepdims=True)
    weights = np.divide(weights, sums, out=np.zeros_like(weights), where=sums > eps)
    near_zero_weight = (weights * (denominators < near_zero_threshold)).sum(axis=1)
    return {
        "foreground_weighted_near_zero_pair_fraction": float(near_zero_weight.mean()),
        "foreground_weighted_mean_inverse_denominator": float(
            (weights / denominators).sum(axis=1).mean()
        ),
    }


def ratio_perturbation_amplification(
    mass: NDArray,
    orientation: NDArray,
    *,
    perturbation_std: float = 1e-4,
    eps: float = 1e-8,
    seed: int = 17,
) -> float:
    """Measure weighted D/C change per unit local orientation perturbation."""
    if not np.isfinite(perturbation_std) or perturbation_std <= 0:
        raise ValueError("perturbation_std must be positive and finite")
    target = structural_descriptors(mass, orientation, eps=eps)
    values = _validate_matrix("orientation", orientation, np.asarray(mass).shape[1])
    perturbed = np.clip(
        values + np.random.default_rng(seed).normal(0, perturbation_std, values.shape),
        -1,
        1,
    )
    changed = structural_descriptors(mass, perturbed, eps=eps)
    difference = 0.5 * (
        np.square(changed.relative_difference - target.relative_difference)
        + np.square(changed.cancellation - target.cancellation)
    )
    weighted_change = (target.pair_weights * difference).sum(axis=1).mean()
    return float(np.sqrt(weighted_change) / perturbation_std)


def ratio_common_scale_error(
    mass: NDArray,
    orientation: NDArray,
    *,
    scale: float = 0.1,
    eps: float = 1e-8,
) -> float:
    """Measure how much pair descriptors change when all orientations rescale."""
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be positive and finite")
    original = structural_descriptors(mass, orientation, eps=eps)
    values = _validate_matrix("orientation", orientation, np.asarray(mass).shape[1])
    scaled = structural_descriptors(mass, values * scale, eps=eps)
    difference = 0.5 * (
        np.square(scaled.relative_difference - original.relative_difference)
        + np.square(scaled.cancellation - original.cancellation)
    )
    return float(
        np.sqrt((original.pair_weights * difference).sum(axis=1).mean())
    )
