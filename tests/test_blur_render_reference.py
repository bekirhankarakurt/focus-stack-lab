"""Check the depth-dependent blur against direct OpenCV Gaussian blur references."""

import cv2
import numpy as np

from focus_stack.synth import make_scene, render_slices


def test_slice_focused_on_constant_depth_is_the_sharp_scene() -> None:
    sharp = make_scene(64, seed=0)
    depth = np.full((64, 64), 0.5, dtype=np.float32)
    focus = np.array([0.0, 0.5, 1.0], dtype=np.float32)
    imgs = render_slices(sharp, depth, focus, max_sigma=4.0, noise_std=0.0)
    np.testing.assert_allclose(imgs[1], sharp, atol=1e-6)


def test_slice_matches_gaussian_reference_at_known_sigma() -> None:
    # depth 0.5, focus 0.75 -> sigma = 4 * 0.25 = 1.0, which is an exact blur level
    sharp = make_scene(64, seed=0)
    depth = np.full((64, 64), 0.5, dtype=np.float32)
    focus = np.array([0.75], dtype=np.float32)
    imgs = render_slices(sharp, depth, focus, max_sigma=4.0, noise_std=0.0)
    reference = cv2.GaussianBlur(sharp, (0, 0), 1.0)
    np.testing.assert_allclose(imgs[0], np.clip(reference, 0.0, 1.0), atol=1e-5)


def test_render_rejects_nonpositive_max_sigma() -> None:
    sharp = make_scene(16, seed=0)
    depth = np.zeros((16, 16), dtype=np.float32)
    try:
        render_slices(sharp, depth, np.array([0.0], dtype=np.float32), max_sigma=0.0)
    except ValueError:
        return
    raise AssertionError("expected ValueError")
