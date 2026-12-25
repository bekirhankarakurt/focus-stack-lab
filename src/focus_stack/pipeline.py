"""End-to-end focus stacking pipeline.

Steps: optional alignment, sharpness per slice, argmax and Laplacian pyramid
fusion, and an optional coarse depth map when focus positions are known.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from focus_stack.align import align_stack
from focus_stack.depth import depth_from_focus
from focus_stack.fuse import DEFAULT_WEIGHT_POWER, fuse_argmax, fuse_laplacian
from focus_stack.sharpness import sharpness_stack

Array = NDArray[np.float32]


@dataclass(frozen=True)
class StackResult:
    """Outputs of :func:`stack_images`.

    Attributes:
        aligned: Slices after alignment, (N, H, W).
        sharpness: Sharpness maps, (N, H, W).
        fused_argmax: All-in-focus image from per-pixel argmax, (H, W).
        fused_laplacian: All-in-focus image from pyramid blending, (H, W).
        depth: Coarse depth map, (H, W), or None when no focus positions are given.
    """

    aligned: Array
    sharpness: Array
    fused_argmax: Array
    fused_laplacian: Array
    depth: Array | None


def stack_images(
    images: ArrayLike,
    focus: Sequence[float] | Array | None = None,
    align: bool = True,
    pyramid_levels: int = 3,
    sharpness_sigma: float = 2.0,
    weight_power: float = DEFAULT_WEIGHT_POWER,
) -> StackResult:
    """Run the focus stacking pipeline on grayscale slices.

    Args:
        images: Slices of shape (N, H, W) with values in [0, 1], in focus order.
        focus: Focus position of each slice in the same order; enables depth.
        align: Whether to register the slices to the middle slice first.
        pyramid_levels: Levels for Laplacian pyramid fusion.
        sharpness_sigma: Window sigma of the sharpness measure.
        weight_power: Exponent applied to sharpness in Laplacian pyramid fusion.

    Raises:
        ValueError: If fewer than two 2-D slices are given.
    """
    stack = np.asarray(images, dtype=np.float32)
    if stack.ndim != 3 or stack.shape[0] < 2:
        raise ValueError("need at least two 2-D slices")
    aligned = align_stack(stack) if align else stack
    sharp = sharpness_stack(aligned, sharpness_sigma)
    depth: Array | None = None
    if focus is not None:
        depth, _ = depth_from_focus(sharp, focus)
    return StackResult(
        aligned=aligned,
        sharpness=sharp,
        fused_argmax=fuse_argmax(aligned, sharp),
        fused_laplacian=fuse_laplacian(aligned, sharp, pyramid_levels, weight_power),
        depth=depth,
    )
