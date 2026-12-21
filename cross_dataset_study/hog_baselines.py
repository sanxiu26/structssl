"""Reproducible OpenCV HOG descriptors used in the hand-crafted baselines."""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray


ORIENTATION_BINS = 9
CELL_SIZE = (4, 4)
BLOCK_SIZE = (8, 8)
BLOCK_STRIDE = (4, 4)


def _uint8_image(image: NDArray[np.generic]) -> NDArray[np.uint8]:
    values = np.asarray(image)
    if values.ndim not in (2, 3) or values.shape[0] == 0 or values.shape[1] == 0:
        raise ValueError("an image must have shape [H,W] or [H,W,C]")
    if values.ndim == 3 and values.shape[2] not in (1, 3):
        raise ValueError("an image must have one or three channels")
    if values.dtype == np.uint8:
        return np.ascontiguousarray(values[:, :, 0] if values.ndim == 3 and values.shape[2] == 1 else values)
    if not np.issubdtype(values.dtype, np.floating):
        raise ValueError("images must use uint8 or floating-point values in [0,1]")
    if not np.isfinite(values).all() or values.min() < 0 or values.max() > 1:
        raise ValueError("floating-point images must be finite and in [0,1]")
    return np.ascontiguousarray(np.rint(values * 255).astype(np.uint8))


def descriptor_size(height: int, width: int) -> int:
    if (
        height < BLOCK_SIZE[1]
        or width < BLOCK_SIZE[0]
        or (height - BLOCK_SIZE[1]) % BLOCK_STRIDE[1]
        or (width - BLOCK_SIZE[0]) % BLOCK_STRIDE[0]
    ):
        raise ValueError("image dimensions are incompatible with the HOG block stride")
    blocks_y = (height - BLOCK_SIZE[1]) // BLOCK_STRIDE[1] + 1
    blocks_x = (width - BLOCK_SIZE[0]) // BLOCK_STRIDE[0] + 1
    cells_per_block = (BLOCK_SIZE[0] // CELL_SIZE[0]) * (
        BLOCK_SIZE[1] // CELL_SIZE[1]
    )
    return blocks_y * blocks_x * cells_per_block * ORIENTATION_BINS


def create_hog(height: int, width: int) -> cv2.HOGDescriptor:
    descriptor_size(height, width)
    return cv2.HOGDescriptor(
        (width, height),
        BLOCK_SIZE,
        BLOCK_STRIDE,
        CELL_SIZE,
        ORIENTATION_BINS,
    )


def _compute_descriptor(
    hog: cv2.HOGDescriptor, image: NDArray[np.uint8]
) -> NDArray[np.float32]:
    descriptor = hog.compute(image)
    if descriptor is None:
        raise RuntimeError("OpenCV failed to compute an HOG descriptor")
    result = np.asarray(descriptor, dtype=np.float32).reshape(-1)
    expected_size = descriptor_size(image.shape[0], image.shape[1])
    if result.shape != (expected_size,) or not np.isfinite(result).all():
        raise RuntimeError("OpenCV returned an invalid HOG descriptor")
    return result


def extract_hog_descriptor(image: NDArray[np.generic]) -> NDArray[np.float32]:
    values = _uint8_image(image)
    height, width = values.shape[:2]
    return _compute_descriptor(create_hog(height, width), values)


def extract_hog_features(
    images: NDArray[np.generic],
) -> NDArray[np.float32]:
    values = np.asarray(images)
    if values.ndim not in (3, 4) or values.shape[0] == 0:
        raise ValueError("images must have shape [N,H,W] or [N,H,W,C]")
    first = _uint8_image(values[0])
    height, width = first.shape[:2]
    hog = create_hog(height, width)
    expected_size = descriptor_size(height, width)
    features = np.empty((values.shape[0], expected_size), dtype=np.float32)
    features[0] = _compute_descriptor(hog, first)
    for index, image in enumerate(values[1:], start=1):
        converted = _uint8_image(image)
        if converted.shape[:2] != (height, width):
            raise ValueError("all images must have the same spatial dimensions")
        features[index] = _compute_descriptor(hog, converted)
    return features


def opencv_version() -> str:
    return cv2.__version__
