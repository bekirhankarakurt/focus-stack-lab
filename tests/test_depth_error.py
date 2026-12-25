"""End-to-end depth-from-focus checks against known ground truth."""

import numpy as np

from focus_stack.depth import depth_from_focus
from focus_stack.metrics import depth_mae
from focus_stack.sharpness import sharpness_stack
from focus_stack.synth import make_scene, make_stack, render_slices


def test_constant_depth_recovers_the_matching_focus_position() -> None:
    sharp = make_scene(64, seed=0)
    depth = np.full((64, 64), 0.5, dtype=np.float32)
    focus = np.linspace(0.0, 1.0, 5).astype(np.float32)
    imgs = render_slices(sharp, depth, focus, noise_std=0.0)
    est, _ = depth_from_focus(sharpness_stack(imgs), focus)
    assert np.mean(np.isclose(est, 0.5)) > 0.9


def test_synthetic_depth_error_is_below_one_slice_spacing() -> None:
    st = make_stack(size=96, n_slices=5, seed=1, noise_std=0.0)
    est, _ = depth_from_focus(sharpness_stack(st.images), st.focus)
    spacing = 1.0 / 4.0
    assert depth_mae(est, st.depth) < spacing
