"""Tests for the synthetic focal stack container."""

import numpy as np
import pytest

from focus_stack.synth import make_stack


def test_stack_shapes_and_focus_positions() -> None:
    st = make_stack(size=48, n_slices=4, seed=2)
    assert st.images.shape == (4, 48, 48)
    assert st.sharp.shape == (48, 48)
    assert st.depth.shape == (48, 48)
    assert st.focus.shape == (4,)
    np.testing.assert_allclose(st.focus, np.linspace(0.0, 1.0, 4), atol=1e-7)
    assert st.images.min() >= 0.0
    assert st.images.max() <= 1.0


def test_stack_is_deterministic() -> None:
    a = make_stack(size=32, n_slices=3, seed=9)
    b = make_stack(size=32, n_slices=3, seed=9)
    np.testing.assert_array_equal(a.images, b.images)
    np.testing.assert_array_equal(a.depth, b.depth)


def test_single_slice_is_rejected() -> None:
    with pytest.raises(ValueError):
        make_stack(size=32, n_slices=1)
