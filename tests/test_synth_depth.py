"""Tests for the synthetic depth field."""

import numpy as np

from focus_stack.synth import make_depth


def test_depth_spans_zero_to_one() -> None:
    d = make_depth(64, seed=1)
    assert d.shape == (64, 64)
    assert d.dtype == np.float32
    assert np.isclose(d.min(), 0.0, atol=1e-6)
    assert np.isclose(d.max(), 1.0, atol=1e-6)


def test_depth_is_smooth() -> None:
    d = make_depth(64, seed=1)
    assert np.abs(np.diff(d, axis=1)).mean() < 0.1


def test_depth_is_deterministic() -> None:
    assert np.array_equal(make_depth(48, seed=2), make_depth(48, seed=2))
