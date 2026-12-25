"""Error metrics used by the benchmark: PSNR for images, MAE for depth maps."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _as_pair(a: ArrayLike, b: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Convert two inputs to float64 arrays of identical shape."""
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    if x.shape != y.shape:
        raise ValueError(f"shape mismatch: {x.shape} vs {y.shape}")
    return x, y


def crop_border(img: ArrayLike, border: int) -> NDArray[np.float64]:
    """Return ``img`` with ``border`` pixels removed from every edge.

    Raises:
        ValueError: If border is negative or not smaller than half the size.
    """
    x = np.asarray(img, dtype=np.float64)
    if border < 0:
        raise ValueError("border must be non-negative")
    if border == 0:
        return x
    if x.ndim < 2 or border * 2 >= min(x.shape[-2], x.shape[-1]):
        raise ValueError("border is too large for the image")
    return x[..., border:-border, border:-border]


def psnr(reference: ArrayLike, estimate: ArrayLike, peak: float = 1.0) -> float:
    """Peak signal-to-noise ratio in dB; returns infinity for identical inputs."""
    x, y = _as_pair(reference, estimate)
    mse = float(np.mean((x - y) ** 2))
    if mse == 0.0:
        return float("inf")
    return float(10.0 * np.log10(peak * peak / mse))


def psnr_cropped(
    reference: ArrayLike,
    estimate: ArrayLike,
    border: int = 4,
    peak: float = 1.0,
) -> float:
    """PSNR after ignoring a border of ``border`` pixels on every side."""
    return psnr(crop_border(reference, border), crop_border(estimate, border), peak=peak)


def depth_mae(estimate: ArrayLike, truth: ArrayLike) -> float:
    """Mean absolute error between a depth map and its ground truth."""
    x, y = _as_pair(estimate, truth)
    return float(np.mean(np.abs(x - y)))
