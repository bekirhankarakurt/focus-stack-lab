"""Tests for the known translation and scale applied to synthetic slices."""

import numpy as np

from focus_stack.metrics import psnr_cropped
from focus_stack.pipeline import stack_images
from focus_stack.synth import apply_misalignment, make_stack


def test_middle_slice_is_left_unchanged() -> None:
    st = make_stack(size=48, n_slices=5, seed=2)
    warped = apply_misalignment(st.images, st.focus)
    mid = st.images.shape[0] // 2
    np.testing.assert_array_equal(warped[mid], st.images[mid])
    assert not np.array_equal(warped[0], st.images[0])


def test_misalignment_is_deterministic() -> None:
    st = make_stack(size=32, n_slices=3, seed=3)
    a = apply_misalignment(st.images, st.focus)
    b = apply_misalignment(st.images, st.focus)
    np.testing.assert_array_equal(a, b)


def test_alignment_improves_psnr_on_a_breathing_stack() -> None:
    st = make_stack(size=64, n_slices=5, seed=1, noise_std=0.0)
    warped = apply_misalignment(st.images, st.focus)
    off = stack_images(warped, focus=st.focus, align=False)
    on = stack_images(warped, focus=st.focus, align=True)
    psnr_off = psnr_cropped(st.sharp, off.fused_argmax, border=4)
    psnr_on = psnr_cropped(st.sharp, on.fused_argmax, border=4)
    assert psnr_on > psnr_off
