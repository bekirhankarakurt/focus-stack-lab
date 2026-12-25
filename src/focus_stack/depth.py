"""Coarse depth-from-focus.

Each pixel's depth is the focus distance of the slice with the highest
sharpness. The result is quantised to the focus positions of the stack, so its
resolution is the spacing between slices.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float32]


def depth_from_focus(
    sharp: Array, focus: Sequence[float] | Array
) -> tuple[Array, NDArray[np.int64]]:
    """Estimate a coarse depth map from sharpness maps.

    Args:
        sharp: Sharpness maps, (N, H, W).
        focus: Focus position of each slice, in the same order as ``sharp``.

    Returns:
        A tuple ``(depth, index)``: the depth map (H, W) with the focus position
        of the sharpest slice per pixel, and the slice index map (H, W).

    Raises:
        ValueError: If the number of focus positions differs from N.
    """
    positions = np.asarray(focus, dtype=np.float32)
    if positions.shape != (sharp.shape[0],):
        raise ValueError("focus must contain one position per slice")
    index = np.argmax(sharp, axis=0).astype(np.int64)
    return positions[index].astype(np.float32), index
