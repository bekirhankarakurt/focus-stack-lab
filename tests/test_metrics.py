"""Tests for PSNR and depth MAE against hand-computed values."""

import numpy as np
import pytest

from focus_stack.metrics import depth_mae, psnr


def test_psnr_of_constant_offset_is_twenty_db() -> None:
    # MSE = 0.01 with peak 1.0 gives 10 * log10(100) = 20 dB
    ref = np.zeros((10, 10), dtype=np.float32)
    assert psnr(ref, ref + 0.1) == pytest.approx(20.0, abs=1e-4)


def test_psnr_of_identical_images_is_infinite() -> None:
    a = np.linspace(0.0, 1.0, 16, dtype=np.float32)
    assert psnr(a, a) == float("inf")


def test_depth_mae_known_value() -> None:
    a = np.array([0.0, 0.5, 1.0])
    b = np.array([0.1, 0.5, 0.7])
    assert depth_mae(a, b) == pytest.approx((0.1 + 0.0 + 0.3) / 3.0)


def test_metrics_reject_shape_mismatch() -> None:
    with pytest.raises(ValueError):
        psnr(np.zeros((2, 2)), np.zeros((3, 3)))
    with pytest.raises(ValueError):
        depth_mae(np.zeros(4), np.zeros(5))


def test_psnr_cropped_ignores_a_bad_border() -> None:
    from focus_stack.metrics import psnr_cropped

    ref = np.zeros((12, 12), dtype=np.float32)
    est = ref.copy()
    est[0, :] = 1.0
    est[-1, :] = 1.0
    est[:, 0] = 1.0
    est[:, -1] = 1.0
    assert psnr_cropped(ref, est, border=1) == float("inf")
    assert psnr(ref, est) < 20.0
