"""Analytic tests for coarse depth-from-focus on hand-built sharpness maps."""

import numpy as np
import pytest

from focus_stack.depth import depth_from_focus


def test_argmax_gives_focus_of_sharpest_slice() -> None:
    sharp = np.zeros((3, 4, 4), dtype=np.float32)
    sharp[1] = 1.0
    sharp[2, :2] = 2.0  # top two rows: slice 2 is sharpest
    focus = np.array([0.0, 0.5, 1.0], dtype=np.float32)
    depth, index = depth_from_focus(sharp, focus)
    expected_index = np.ones((4, 4), dtype=np.int64)
    expected_index[:2] = 2
    np.testing.assert_array_equal(index, expected_index)
    np.testing.assert_allclose(depth, focus[expected_index])


def test_mismatched_focus_count_is_rejected() -> None:
    with pytest.raises(ValueError):
        depth_from_focus(np.zeros((3, 4, 4), dtype=np.float32), np.array([0.0, 1.0]))
