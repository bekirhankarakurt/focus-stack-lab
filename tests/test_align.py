"""Tests for ECC affine alignment using a known translation."""

import cv2
import numpy as np

from focus_stack.align import align_stack
from focus_stack.synth import make_scene


def test_identical_frames_are_unchanged() -> None:
    s = make_scene(64, seed=5)
    stack = np.stack([s, s, s])
    out = align_stack(stack, ref_index=1)
    np.testing.assert_allclose(out, stack, atol=1e-3)


def test_alignment_recovers_a_known_translation() -> None:
    s = make_scene(64, seed=5)
    shift = np.float32([[1, 0, 3], [0, 1, -2]])
    moved = cv2.warpAffine(s, shift, (64, 64), borderMode=cv2.BORDER_REFLECT)
    out = align_stack(np.stack([s, moved]), ref_index=0)[1]
    inner = (slice(10, -10), slice(10, -10))
    before = np.abs(moved - s)[inner].mean()
    after = np.abs(out - s)[inner].mean()
    assert after < 0.5 * before
