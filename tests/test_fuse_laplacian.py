"""Tests for Laplacian pyramid fusion."""

import numpy as np
import pytest

from focus_stack.fuse import fuse_argmax, fuse_laplacian
from focus_stack.metrics import psnr
from focus_stack.sharpness import sharpness_stack
from focus_stack.synth import make_scene, make_stack


def test_identical_slices_reconstruct_exactly() -> None:
    s = make_scene(64, seed=4)
    stack = np.stack([s, s, s])
    fused = fuse_laplacian(stack, sharpness_stack(stack), levels=3)
    np.testing.assert_allclose(fused, s, atol=1e-4)


def test_blend_is_closer_to_sharp_than_plain_mean() -> None:
    s = make_scene(64, seed=4)
    flat = np.full_like(s, float(s.mean()))
    stack = np.stack([s, flat])
    fused = fuse_laplacian(stack, sharpness_stack(stack), levels=3)
    mean_image = (s + flat) / 2.0
    assert psnr(s, fused) > psnr(s, mean_image)


def test_powered_weights_stay_close_to_argmax_on_a_focal_stack() -> None:
    st = make_stack(size=64, n_slices=5, seed=4, noise_std=0.0)
    sharp = sharpness_stack(st.images)
    fused = fuse_laplacian(st.images, sharp, levels=3)
    argmax = fuse_argmax(st.images, sharp)
    # Selective weights should keep the pyramid blend from trailing argmax by many dB.
    assert psnr(st.sharp, fused) > psnr(st.sharp, argmax) - 3.0


def test_zero_levels_is_rejected() -> None:
    s = make_scene(32, seed=4)
    stack = np.stack([s, s])
    with pytest.raises(ValueError):
        fuse_laplacian(stack, sharpness_stack(stack), levels=0)


def test_nonpositive_weight_power_is_rejected() -> None:
    s = make_scene(32, seed=4)
    stack = np.stack([s, s])
    with pytest.raises(ValueError):
        fuse_laplacian(stack, sharpness_stack(stack), weight_power=0.0)
