"""Benchmark on synthetic focal stacks.

For each seed a stack with a known sharp image and depth map is generated. The
report compares PSNR against the sharp image for one mid-focus slice, for argmax
fusion and for Laplacian pyramid fusion, and the mean absolute depth error of
the coarse depth-from-focus map.

With ``misalign=True`` each non-reference slice is warped by a known translation
and scale (focus breathing). PSNR is then reported with alignment off and on,
ignoring a border of a few pixels in both cases.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np

from focus_stack.metrics import crop_border, depth_mae, psnr, psnr_cropped
from focus_stack.pipeline import stack_images
from focus_stack.synth import apply_misalignment, make_stack

METRIC_KEYS: tuple[str, ...] = (
    "psnr_single_slice",
    "psnr_argmax",
    "psnr_laplacian",
    "depth_mae",
)

MISALIGN_METRIC_KEYS: tuple[str, ...] = (
    "psnr_single_slice",
    "psnr_argmax_noalign",
    "psnr_argmax_align",
    "psnr_laplacian_noalign",
    "psnr_laplacian_align",
    "depth_mae_align",
)

DEFAULT_BORDER = 4


def _metric_keys(misalign: bool) -> tuple[str, ...]:
    return MISALIGN_METRIC_KEYS if misalign else METRIC_KEYS


def run_case(
    size: int,
    n_slices: int,
    seed: int,
    max_sigma: float = 4.0,
    noise_std: float = 0.005,
    misalign: bool = False,
    border: int = DEFAULT_BORDER,
) -> dict[str, float]:
    """Run one synthetic case and return the metrics for that mode.

    Without misalignment, alignment is disabled because the synthetic slices
    are already registered. With misalignment, a known translation and scale
    are applied and PSNR is measured with alignment off and on, using the same
    cropped interior in both cases.

    Raises:
        RuntimeError: If the pipeline did not produce a depth map.
    """
    st = make_stack(
        size=size, n_slices=n_slices, seed=seed, max_sigma=max_sigma, noise_std=noise_std
    )
    images = apply_misalignment(st.images, st.focus) if misalign else st.images
    mid = int(np.argmin(np.abs(st.focus - 0.5)))
    if not misalign:
        res = stack_images(images, focus=st.focus, align=False)
        if res.depth is None:
            raise RuntimeError("depth map missing from pipeline result")
        return {
            "psnr_single_slice": psnr(st.sharp, images[mid]),
            "psnr_argmax": psnr(st.sharp, res.fused_argmax),
            "psnr_laplacian": psnr(st.sharp, res.fused_laplacian),
            "depth_mae": depth_mae(res.depth, st.depth),
        }

    off = stack_images(images, focus=st.focus, align=False)
    on = stack_images(images, focus=st.focus, align=True)
    if off.depth is None or on.depth is None:
        raise RuntimeError("depth map missing from pipeline result")
    sharp_c = crop_border(st.sharp, border)
    depth_c = crop_border(st.depth, border)
    return {
        "psnr_single_slice": psnr_cropped(st.sharp, images[mid], border=border),
        "psnr_argmax_noalign": psnr(sharp_c, crop_border(off.fused_argmax, border)),
        "psnr_argmax_align": psnr(sharp_c, crop_border(on.fused_argmax, border)),
        "psnr_laplacian_noalign": psnr(sharp_c, crop_border(off.fused_laplacian, border)),
        "psnr_laplacian_align": psnr(sharp_c, crop_border(on.fused_laplacian, border)),
        "depth_mae_align": depth_mae(crop_border(on.depth, border), depth_c),
    }


def summarize(
    rows: list[dict[str, float]],
    keys: Sequence[str] | None = None,
) -> dict[str, float]:
    """Return the mean of each metric over the rows.

    Raises:
        ValueError: If no rows are given.
    """
    if not rows:
        raise ValueError("no rows to summarize")
    metric_keys = tuple(keys) if keys is not None else tuple(k for k in rows[0] if k != "seed")
    return {k: float(np.mean([r[k] for r in rows])) for k in metric_keys}


def run_benchmark(
    seeds: Iterable[int],
    size: int = 128,
    n_slices: int = 5,
    max_sigma: float = 4.0,
    noise_std: float = 0.005,
    misalign: bool = False,
    border: int = DEFAULT_BORDER,
) -> tuple[list[dict[str, float]], dict[str, float]]:
    """Run the benchmark over several seeds.

    Returns:
        ``(rows, means)``: one row per seed (with a ``seed`` entry) and the mean
        of every metric.
    """
    keys = _metric_keys(misalign)
    rows = [
        {
            "seed": float(s),
            **run_case(size, n_slices, s, max_sigma, noise_std, misalign, border),
        }
        for s in seeds
    ]
    return rows, summarize(rows, keys)


def format_markdown(
    rows: list[dict[str, float]],
    means: dict[str, float],
    keys: Sequence[str] | None = None,
) -> str:
    """Render benchmark rows and means as a markdown table.

    PSNR is in dB against the sharp ground truth; depth error is in units of the
    normalised depth range [0, 1].
    """
    metric_keys = tuple(keys) if keys is not None else tuple(means)
    header = "| seed | " + " | ".join(metric_keys) + " |"
    separator = "|" + "---|" * (len(metric_keys) + 1)
    lines = [header, separator]
    for row in rows:
        values = " | ".join(f"{row[k]:.3f}" for k in metric_keys)
        lines.append(f"| {int(row['seed'])} | {values} |")
    mean_values = " | ".join(f"{means[k]:.3f}" for k in metric_keys)
    lines.append(f"| mean | {mean_values} |")
    return "\n".join(lines)
