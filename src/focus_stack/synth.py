"""Synthetic focal-stack generator with a known sharp image and depth map.

A grayscale texture stands in for the all-in-focus scene and a smooth field in
[0, 1] stands in for depth. Slice ``k`` is focused at ``focus[k]``: a pixel at
depth ``z`` is blurred with a Gaussian of sigma ``max_sigma * |z - focus[k]|``
and Gaussian sensor noise is added. All randomness comes from fixed seeds.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float32]

# Known misalignment used by the optional breathing benchmark. The middle slice
# stays put so the fused result can still be compared with the original scene.
DEFAULT_MAX_SHIFT = 2.5
DEFAULT_MAX_SCALE = 0.03


@dataclass(frozen=True)
class SyntheticStack:
    """Ground truth and observations of a synthetic focal stack.

    Attributes:
        sharp: All-in-focus scene, shape (H, W), values in [0, 1].
        depth: Ground-truth depth in [0, 1], shape (H, W).
        focus: Focus distance of each slice in [0, 1], shape (N,).
        images: Observed slices, shape (N, H, W), values in [0, 1].
    """

    sharp: Array
    depth: Array
    focus: Array
    images: Array


def make_scene(size: int, seed: int) -> Array:
    """Return a textured grayscale scene of shape (size, size) with values in [0, 1].

    The texture is smoothed white noise (fine detail) mixed with a low-frequency
    sinusoid, so that the sharpness measure has content to respond to.
    """
    rng = np.random.default_rng(seed)
    noise = rng.random((size, size), dtype=np.float32)
    texture = np.asarray(cv2.GaussianBlur(noise, (0, 0), 1.0), dtype=np.float32)
    texture = (texture - texture.min()) / (texture.max() - texture.min() + 1e-12)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / float(size)
    waves = 0.5 + 0.5 * np.sin(2.0 * np.pi * (3.0 * xx + 2.0 * yy))
    scene = 0.7 * texture + 0.3 * waves.astype(np.float32)
    return np.clip(scene, 0.0, 1.0).astype(np.float32)


def make_depth(size: int, seed: int) -> Array:
    """Return a smooth depth field of shape (size, size) normalised to [0, 1].

    A 4x4 random grid is upsampled with bicubic interpolation and blurred.
    """
    rng = np.random.default_rng(seed + 1000)
    coarse = rng.random((4, 4), dtype=np.float32)
    depth = np.asarray(
        cv2.resize(coarse, (size, size), interpolation=cv2.INTER_CUBIC), dtype=np.float32
    )
    depth = np.asarray(
        cv2.GaussianBlur(depth, (0, 0), max(size / 16.0, 1.0)),
        dtype=np.float32,
    )
    depth = (depth - depth.min()) / (depth.max() - depth.min() + 1e-12)
    return depth.astype(np.float32)


def _blur(img: Array, sigma: float) -> Array:
    """Gaussian blur with sigma 0 meaning no blur."""
    if sigma <= 0.0:
        return img.copy()
    return np.asarray(cv2.GaussianBlur(img, (0, 0), sigma), dtype=np.float32)


def render_slices(
    sharp: Array,
    depth: Array,
    focus: Array,
    max_sigma: float = 4.0,
    noise_std: float = 0.005,
    seed: int = 0,
    n_levels: int = 9,
) -> Array:
    """Render one blurred, noisy slice per focus position.

    Blur is spatially varying: each pixel uses the blur level nearest to
    ``max_sigma * |depth - focus|``. Blur levels are precomputed on a uniform
    grid of ``n_levels`` sigmas in ``[0, max_sigma]``.

    Args:
        sharp: All-in-focus image, (H, W), values in [0, 1].
        depth: Depth map in [0, 1], (H, W).
        focus: Focus positions in [0, 1], (N,).
        max_sigma: Blur sigma for a pixel whose depth is 1 away from focus.
        noise_std: Standard deviation of additive Gaussian noise.
        seed: Seed for the noise generator.
        n_levels: Number of precomputed blur levels (at least 2).

    Returns:
        Slices of shape (N, H, W) with values clipped to [0, 1].

    Raises:
        ValueError: If max_sigma is not positive or n_levels is below 2.
    """
    if max_sigma <= 0.0 or n_levels < 2:
        raise ValueError("max_sigma must be positive and n_levels at least 2")
    levels = np.linspace(0.0, max_sigma, n_levels)
    bank = np.stack([_blur(sharp, float(s)) for s in levels]).astype(np.float32)
    rng = np.random.default_rng(seed + 7)
    slices: list[Array] = []
    for f in focus:
        sigma = max_sigma * np.abs(depth - f)
        idx = np.rint(sigma / max_sigma * (n_levels - 1)).astype(np.int64)
        img = np.take_along_axis(bank, idx[None], axis=0)[0]
        img = img + rng.normal(0.0, noise_std, img.shape).astype(np.float32)
        slices.append(np.clip(img, 0.0, 1.0).astype(np.float32))
    return np.stack(slices).astype(np.float32)


def slice_breathing_warp(
    focus_value: float,
    ref_focus: float,
    max_shift: float = DEFAULT_MAX_SHIFT,
    max_scale: float = DEFAULT_MAX_SCALE,
) -> Array:
    """Return the 2x3 warp that applies known translation and scale for one slice.

    Scale and shift grow with the focus offset from the reference slice, which
    mimics focus breathing: the image expands or contracts slightly as the
    focus distance changes, and the optical centre drifts by a pixel or two.
    """
    delta = float(focus_value) - float(ref_focus)
    scale = 1.0 + max_scale * (2.0 * delta)
    tx = max_shift * delta
    ty = -0.6 * max_shift * delta
    return np.array([[scale, 0.0, tx], [0.0, scale, ty]], dtype=np.float32)


def apply_misalignment(
    images: Array,
    focus: Array,
    max_shift: float = DEFAULT_MAX_SHIFT,
    max_scale: float = DEFAULT_MAX_SCALE,
) -> Array:
    """Warp every slice except the middle one by a known translation and scale.

    The middle slice is the alignment reference and is left unchanged, so a
    fused result can still be compared with the original sharp scene. Other
    slices receive the warp from :func:`slice_breathing_warp`.

    Args:
        images: Slices, (N, H, W).
        focus: Focus position of each slice, (N,).
        max_shift: Peak translation in pixels at a focus offset of 0.5.
        max_scale: Peak relative scale change at a focus offset of 0.5.

    Returns:
        Misaligned slices of shape (N, H, W).
    """
    stack = np.asarray(images, dtype=np.float32)
    positions = np.asarray(focus, dtype=np.float32)
    n, h, w = stack.shape
    ref = n // 2
    ref_focus = float(positions[ref])
    cx = 0.5 * float(w - 1)
    cy = 0.5 * float(h - 1)
    out = np.empty_like(stack)
    for k in range(n):
        if k == ref:
            out[k] = stack[k]
            continue
        warp = slice_breathing_warp(
            float(positions[k]),
            ref_focus,
            max_shift=max_shift,
            max_scale=max_scale,
        )
        # Scale about the image centre, then apply the translation.
        scale = float(warp[0, 0])
        tx = float(warp[0, 2])
        ty = float(warp[1, 2])
        centred = np.array(
            [
                [scale, 0.0, (1.0 - scale) * cx + tx],
                [0.0, scale, (1.0 - scale) * cy + ty],
            ],
            dtype=np.float32,
        )
        warped = cv2.warpAffine(
            stack[k],
            centred,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        )
        out[k] = np.asarray(warped, dtype=np.float32)
    return out


def make_stack(
    size: int = 128,
    n_slices: int = 5,
    seed: int = 0,
    max_sigma: float = 4.0,
    noise_std: float = 0.005,
) -> SyntheticStack:
    """Generate a complete synthetic focal stack with ground truth.

    Focus positions are evenly spaced over [0, 1], so the spacing between
    neighbouring slices is ``1 / (n_slices - 1)``.

    Raises:
        ValueError: If n_slices is below 2.
    """
    if n_slices < 2:
        raise ValueError("a focal stack needs at least two slices")
    sharp = make_scene(size, seed)
    depth = make_depth(size, seed)
    focus = np.linspace(0.0, 1.0, n_slices).astype(np.float32)
    images = render_slices(sharp, depth, focus, max_sigma, noise_std, seed)
    return SyntheticStack(sharp=sharp, depth=depth, focus=focus, images=images)
