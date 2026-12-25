"""Integration test: synth writes slices, stack fuses them and writes outputs."""

import cv2
import numpy as np

from focus_stack.cli import main


def test_synth_then_stack_round_trip(tmp_path):
    stack_dir = tmp_path / "stack"
    synth_args = ["--size", "64", "--slices", "3", "--seed", "1", "--noise", "0"]
    code = main(["synth", *synth_args, "--out", str(stack_dir)])
    assert code == 0
    gt = np.load(stack_dir / "ground_truth.npz")
    assert gt["sharp"].shape == (64, 64)

    paths = sorted(str(p) for p in stack_dir.glob("slice_*.png"))
    assert len(paths) == 3
    out = tmp_path / "result"
    code = main(["stack", *paths, "--focus", "0,0.5,1", "--no-align", "--out", str(out)])
    assert code == 0

    fused = cv2.imread(str(out / "fused_laplacian.png"), cv2.IMREAD_GRAYSCALE)
    assert fused is not None
    assert fused.shape == (64, 64)
    depth = np.load(out / "depth.npy")
    assert depth.shape == (64, 64)
    assert np.isin(depth, [0.0, 0.5, 1.0]).all()
