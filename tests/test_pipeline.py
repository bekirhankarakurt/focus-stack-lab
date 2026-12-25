"""Tests for the end-to-end pipeline output contract."""

import numpy as np
import pytest

from focus_stack.pipeline import stack_images
from focus_stack.synth import make_stack


def test_pipeline_output_shapes_and_ranges() -> None:
    st = make_stack(size=64, n_slices=3, seed=0, noise_std=0.0)
    res = stack_images(st.images, focus=st.focus, align=False)
    assert res.aligned.shape == (3, 64, 64)
    assert res.sharpness.shape == (3, 64, 64)
    assert res.fused_argmax.shape == (64, 64)
    assert res.fused_laplacian.shape == (64, 64)
    assert res.depth is not None
    assert res.depth.shape == (64, 64)
    assert res.fused_laplacian.min() >= 0.0
    assert res.fused_laplacian.max() <= 1.0


def test_pipeline_without_focus_returns_no_depth() -> None:
    st = make_stack(size=32, n_slices=3, seed=0)
    res = stack_images(st.images, align=False)
    assert res.depth is None


def test_pipeline_rejects_a_single_slice() -> None:
    with pytest.raises(ValueError):
        stack_images(np.zeros((1, 8, 8), dtype=np.float32), align=False)
