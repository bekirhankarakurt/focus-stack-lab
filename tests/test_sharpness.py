"""Tests for the sharpness measure against analytic and OpenCV references."""

import cv2
import numpy as np
import pytest

from focus_stack.sharpness import sharpness_map, sharpness_stack
from focus_stack.synth import make_scene


def test_flat_image_has_zero_sharpness() -> None:
    flat = np.full((40, 40), 0.3, dtype=np.float32)
    assert np.abs(sharpness_map(flat)).max() < 1e-6


def test_linear_ramp_has_zero_interior_sharpness() -> None:
    # The discrete Laplacian of a linear ramp is exactly zero away from the border.
    ramp = np.tile(np.linspace(0.0, 1.0, 64, dtype=np.float32), (64, 1))
    interior = sharpness_map(ramp, sigma=2.0)[12:-12, 12:-12]
    assert interior.max() < 1e-5


def test_blurring_lowers_mean_sharpness() -> None:
    sharp = make_scene(64, seed=1)
    blurred = cv2.GaussianBlur(sharp, (0, 0), 2.0)
    assert sharpness_map(sharp).mean() > sharpness_map(blurred).mean()


def test_stack_matches_per_slice_maps() -> None:
    a = make_scene(32, seed=1)
    b = cv2.GaussianBlur(a, (0, 0), 1.0)
    stack = sharpness_stack(np.stack([a, b]))
    assert stack.shape == (2, 32, 32)
    np.testing.assert_allclose(stack[1], sharpness_map(b), atol=1e-6)


def test_nonpositive_sigma_is_rejected() -> None:
    with pytest.raises(ValueError):
        sharpness_map(np.zeros((8, 8), dtype=np.float32), sigma=0.0)
