"""Tests for the synthetic scene texture."""

import numpy as np

from focus_stack.synth import make_scene


def test_scene_shape_dtype_and_range() -> None:
    img = make_scene(64, seed=3)
    assert img.shape == (64, 64)
    assert img.dtype == np.float32
    assert img.min() >= 0.0
    assert img.max() <= 1.0


def test_scene_is_deterministic_per_seed() -> None:
    assert np.array_equal(make_scene(32, 5), make_scene(32, 5))
    assert not np.array_equal(make_scene(32, 5), make_scene(32, 6))


def test_scene_has_visible_texture() -> None:
    assert make_scene(64, seed=0).std() > 0.05
