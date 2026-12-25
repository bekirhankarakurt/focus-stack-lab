"""Tests for the benchmark helpers and the report format."""

import pytest

from focus_stack.bench import (
    METRIC_KEYS,
    MISALIGN_METRIC_KEYS,
    format_markdown,
    run_benchmark,
    run_case,
    summarize,
)


def _row(seed: float, value: float) -> dict[str, float]:
    row = {"seed": seed}
    row.update({k: value for k in METRIC_KEYS})
    return row


def test_summarize_takes_the_mean_of_each_metric() -> None:
    rows = [_row(0.0, 10.0), _row(1.0, 20.0)]
    means = summarize(rows)
    assert set(means) == set(METRIC_KEYS)
    assert all(v == pytest.approx(15.0) for v in means.values())


def test_summarize_rejects_empty_input() -> None:
    with pytest.raises(ValueError):
        summarize([])


def test_format_markdown_has_header_rows_and_mean() -> None:
    rows = [_row(0.0, 1.5)]
    text = format_markdown(rows, summarize(rows))
    lines = text.splitlines()
    assert lines[0].startswith("| seed | psnr_single_slice")
    assert lines[2] == "| 0 | 1.500 | 1.500 | 1.500 | 1.500 |"
    assert lines[-1].startswith("| mean |")


def test_run_case_reports_all_metrics_in_range() -> None:
    row = run_case(size=48, n_slices=3, seed=0)
    assert set(row) == set(METRIC_KEYS)
    assert 0.0 <= row["depth_mae"] <= 1.0


def test_run_benchmark_returns_one_row_per_seed() -> None:
    rows, means = run_benchmark([0, 1], size=32, n_slices=3)
    assert [int(r["seed"]) for r in rows] == [0, 1]
    assert set(means) == set(METRIC_KEYS)


def test_misaligned_case_reports_alignment_on_and_off() -> None:
    row = run_case(size=48, n_slices=5, seed=0, misalign=True, border=4)
    assert set(row) == set(MISALIGN_METRIC_KEYS)
    # Alignment should recover most of the known breathing warp on the interior.
    assert row["psnr_argmax_align"] > row["psnr_argmax_noalign"]
    assert row["psnr_laplacian_align"] > row["psnr_laplacian_noalign"]


def test_misaligned_benchmark_table_uses_alignment_columns() -> None:
    rows, means = run_benchmark([0], size=32, n_slices=3, misalign=True, border=3)
    text = format_markdown(rows, means, keys=MISALIGN_METRIC_KEYS)
    assert "psnr_argmax_align" in text
    assert "psnr_laplacian_noalign" in text
    assert set(means) == set(MISALIGN_METRIC_KEYS)
