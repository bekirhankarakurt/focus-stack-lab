"""Frame alignment for focal stacks using ECC affine registration.

Each slice is registered to a reference slice by maximising the enhanced
correlation coefficient (ECC) under an affine motion model, which covers
translation and scale (and also shear and small rotation). If ECC does not
converge, the identity warp is used and the slice is left unchanged.
"""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float32]


def estimate_warp(reference: Array, moving: Array, max_iter: int = 100, eps: float = 1e-5) -> Array:
    """Estimate the 2x3 affine warp that maps ``moving`` onto ``reference``.

    Returns:
        The 2x3 warp matrix; the identity if ECC fails to converge.
    """
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, max_iter, eps)
    warp = np.eye(2, 3, dtype=np.float32)
    template = np.asarray(reference, dtype=np.float32)
    source = np.asarray(moving, dtype=np.float32)
    mask = np.full(template.shape, 255, dtype=np.uint8)
    try:
        _, estimated = cv2.findTransformECC(
            template,
            source,
            warp,
            cv2.MOTION_AFFINE,
            criteria,
            mask,
            5,
        )
    except cv2.error:
        return np.eye(2, 3, dtype=np.float32)
    return np.asarray(estimated, dtype=np.float32)


def align_stack(images: Array, ref_index: int | None = None) -> Array:
    """Align every slice of a stack to one reference slice.

    Args:
        images: Slices, (N, H, W).
        ref_index: Index of the reference slice; defaults to the middle slice.

    Returns:
        Aligned slices of shape (N, H, W).

    Raises:
        ValueError: If ``images`` is not a 3-D array.
    """
    stack = np.asarray(images, dtype=np.float32)
    if stack.ndim != 3:
        raise ValueError("expected an array of shape (N, H, W)")
    ref = stack.shape[0] // 2 if ref_index is None else ref_index
    reference = stack[ref]
    h, w = int(reference.shape[0]), int(reference.shape[1])
    out = np.empty_like(stack)
    for k in range(stack.shape[0]):
        frame = stack[k]
        if k == ref:
            out[k] = frame
            continue
        warp = estimate_warp(reference, frame)
        warped = cv2.warpAffine(
            frame,
            warp,
            (w, h),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REFLECT,
        )
        out[k] = np.asarray(warped, dtype=np.float32)
    return out
