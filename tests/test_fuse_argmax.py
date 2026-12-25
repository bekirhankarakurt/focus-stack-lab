"""Tests for argmax fusion."""

import numpy as np

from focus_stack.fuse import fuse_argmax
from focus_stack.sharpness import sharpness_stack
from focus_stack.synth import make_scene


def test_identical_slices_return_the_same_image() -> None:
    s = make_scene(48, seed=2)
    stack = np.stack([s, s, s])
    fused = fuse_argmax(stack, sharpness_stack(stack))
    np.testing.assert_array_equal(fused, s)


def test_sharp_slice_wins_over_flat_slice() -> None:
    s = make_scene(48, seed=2)
    flat = np.full_like(s, float(s.mean()))
    # flat comes first: on pixels where the sharp slice has any sharpness it must win
    stack = np.stack([flat, s])
    fused = fuse_argmax(stack, sharpness_stack(stack))
    assert np.mean(np.isclose(fused, s, atol=1e-6)) > 0.99
