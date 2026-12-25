"""Per-pixel sharpness measure used to weight focal slices.

Sharpness is the magnitude of the discrete Laplacian, averaged over a Gaussian
window. The window turns a noisy per-pixel response into a local energy, which
is more stable for choosing the sharpest slice.
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float32]


def sharpness_map(img: Array, sigma: float = 2.0) -> Array:
    """Return the local sharpness of a grayscale image.

    Args:
        img: Grayscale image, (H, W).
        sigma: Standard deviation of the Gaussian averaging window in pixels.

    Returns:
        Non-negative sharpness map of shape (H, W).

    Raises:
        ValueError: If sigma is not positive.
    """
    if sigma <= 0.0:
        raise ValueError("sigma must be positive")
    lap = cv2.Laplacian(
        np.asarray(img, dtype=np.float32),
        cv2.CV_32F,
        ksize=3,
        borderType=cv2.BORDER_REFLECT,
    )
    energy = np.asarray(np.abs(lap), dtype=np.float32)
    return np.asarray(cv2.GaussianBlur(energy, (0, 0), sigma), dtype=np.float32)


def sharpness_stack(images: Sequence[Array] | Array, sigma: float = 2.0) -> Array:
    """Return the sharpness maps of several slices as an array of shape (N, H, W)."""
    stack = np.asarray(images, dtype=np.float32)
    return np.stack([sharpness_map(stack[k], sigma) for k in range(stack.shape[0])]).astype(
        np.float32
    )
