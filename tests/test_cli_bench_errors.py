"""CLI tests: benchmark output and error handling."""

import pytest

from focus_stack.cli import main


def test_bench_prints_markdown_table(capsys):
    assert main(["bench", "--size", "48", "--slices", "3", "--seeds", "1"]) == 0
    out = capsys.readouterr().out
    assert "psnr_argmax" in out
    assert "| mean |" in out


def test_bench_misalign_prints_alignment_columns(capsys):
    args = ["bench", "--size", "48", "--slices", "3", "--seeds", "1", "--misalign"]
    assert main(args) == 0
    out = capsys.readouterr().out
    assert "psnr_argmax_align" in out
    assert "psnr_argmax_noalign" in out
    assert "| mean |" in out


def test_stack_with_one_image_exits(tmp_path):
    with pytest.raises(SystemExit):
        main(["stack", str(tmp_path / "missing.png"), "--out", str(tmp_path / "o")])


def test_stack_rejects_focus_count_mismatch(tmp_path):
    stack_dir = tmp_path / "stack"
    main(["synth", "--size", "32", "--slices", "3", "--out", str(stack_dir)])
    paths = sorted(str(p) for p in stack_dir.glob("slice_*.png"))
    with pytest.raises(SystemExit):
        main(["stack", *paths, "--focus", "0,1", "--out", str(tmp_path / "o")])
