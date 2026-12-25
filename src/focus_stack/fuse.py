"""Fusion of aligned focal slices into one all-in-focus image.

``fuse_argmax`` takes every pixel from the slice with the highest sharpness.
``fuse_laplacian`` blends Laplacian pyramids using sharpness weights that are
themselves smoothed by a Gaussian pyramid, which hides seams at depth edges.
"""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import ArrayLike, NDArray

Array = NDArray[np.float32]

# Default exponent applied to sharpness before pyramid weighting. Values above 1
# suppress blurred slices that would otherwise keep a large share of the blend.
DEFAULT_WEIGHT_POWER = 12.0


def _as_f32(img: ArrayLike) -> Array:
    """Return a float32 array from an image-like input."""
    return np.asarray(img, dtype=np.float32)


def fuse_argmax(images: Array, sharp: Array) -> Array:
    """Pick each pixel from the slice with the highest sharpness.

    Args:
        images: Aligned slices, (N, H, W).
        sharp: Sharpness maps of the same shape, (N, H, W).

    Returns:
        Fused image of shape (H, W).
    """
    idx = np.argmax(sharp, axis=0)
    chosen = np.take_along_axis(images.astype(np.float32), idx[None], axis=0)[0]
    return chosen.astype(np.float32)


def _gauss_pyramid(img: Array, levels: int) -> list[Array]:
    """Return a Gaussian pyramid with ``levels`` reductions (finest first)."""
    pyr: list[Array] = [_as_f32(img)]
    for _ in range(levels):
        pyr.append(_as_f32(cv2.pyrDown(pyr[-1])))
    return pyr


def _laplacian_pyramid(img: Array, levels: int) -> list[Array]:
    """Return a Laplacian pyramid whose last entry is the coarsest Gaussian level."""
    gp = _gauss_pyramid(img, levels)
    lp: list[Array] = []
    for i in range(levels):
        up = _as_f32(cv2.pyrUp(gp[i + 1], dstsize=(gp[i].shape[1], gp[i].shape[0])))
        lp.append(_as_f32(gp[i] - up))
    lp.append(gp[levels])
    return lp


def fuse_laplacian(
    images: Array,
    sharp: Array,
    levels: int = 3,
    weight_power: float = DEFAULT_WEIGHT_POWER,
) -> Array:
    """Fuse slices by blending Laplacian pyramids with sharpness weights.

    For every pyramid level the weights are the Gaussian-pyramid reductions of
    ``(S_k + 1e-8) ** weight_power``, normalised so that they sum to one across
    slices. Raising sharpness to a power greater than 1 makes the blend more
    selective: a slightly blurred slice keeps far less weight than with raw
    sharpness, so it cannot pull the reconstruction away from the in-focus
    slice. The blended pyramid is then collapsed back to full resolution.

    With identical inputs every slice receives the same weight, so the output
    equals the input.

    Args:
        images: Aligned slices, (N, H, W), values in [0, 1].
        sharp: Sharpness maps, (N, H, W), non-negative.
        levels: Number of pyramid levels below the coarsest one (at least 1).
        weight_power: Exponent applied to sharpness before weighting. Must be
            positive. ``1.0`` recovers linear sharpness weights; the default
            ``12.0`` is the value selected on tuning seeds 100-109.

    Returns:
        Fused image of shape (H, W), clipped to [0, 1].

    Raises:
        ValueError: If levels is below 1 or weight_power is not positive.
    """
    if levels < 1:
        raise ValueError("levels must be at least 1")
    if weight_power <= 0.0:
        raise ValueError("weight_power must be positive")
    n = images.shape[0]
    base = _as_f32(sharp) + np.float32(1e-8)
    weights = _as_f32(np.power(base, np.float32(weight_power)))
    wp = [_gauss_pyramid(weights[i], levels) for i in range(n)]
    lp = [_laplacian_pyramid(_as_f32(images[i]), levels) for i in range(n)]
    blended: list[Array] = []
    for lvl in range(levels + 1):
        total = np.zeros_like(wp[0][lvl])
        acc = np.zeros_like(lp[0][lvl])
        for i in range(n):
            total = total + wp[i][lvl]
            acc = acc + wp[i][lvl] * lp[i][lvl]
        blended.append(_as_f32(acc / total))
    out = blended[-1]
    for lvl in range(levels - 1, -1, -1):
        size = (blended[lvl].shape[1], blended[lvl].shape[0])
        up = _as_f32(cv2.pyrUp(out, dstsize=size))
        out = _as_f32(up + blended[lvl])
    return np.clip(out, 0.0, 1.0).astype(np.float32)
