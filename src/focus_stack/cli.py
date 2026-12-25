"""Command-line interface: ``focus-stack synth | stack | bench``.

synth  write a synthetic focal stack as PNG slices plus ground_truth.npz
stack  fuse grayscale slices (sorted input order = focus order) and write
       fused images and, when --focus is given, a depth map
bench  run the synthetic benchmark and print a markdown table
"""

from __future__ import annotations

import argparse
import glob
from collections.abc import Callable, Sequence
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from focus_stack.bench import MISALIGN_METRIC_KEYS, format_markdown, run_benchmark
from focus_stack.pipeline import stack_images
from focus_stack.synth import make_stack


def _to_u8(img: NDArray[np.float32]) -> NDArray[np.uint8]:
    """Convert a [0, 1] float image to uint8."""
    return np.clip(np.rint(img * 255.0), 0, 255).astype(np.uint8)


def _expand(patterns: Sequence[str]) -> list[str]:
    """Expand glob patterns (the shell may not do it on Windows); keep literal paths."""
    paths: list[str] = []
    for pattern in patterns:
        matches = sorted(glob.glob(pattern))
        paths.extend(matches if matches else [pattern])
    return paths


def _build_parser() -> argparse.ArgumentParser:
    """Create the argument parser with its three subcommands."""
    parser = argparse.ArgumentParser(prog="focus-stack", description="Focus stacking lab.")
    sub = parser.add_subparsers(dest="command", required=True)

    synth = sub.add_parser("synth", help="write a synthetic focal stack with ground truth")
    synth.add_argument("--size", type=int, default=128)
    synth.add_argument("--slices", type=int, default=5)
    synth.add_argument("--seed", type=int, default=0)
    synth.add_argument("--max-sigma", type=float, default=4.0)
    synth.add_argument("--noise", type=float, default=0.005)
    synth.add_argument("--out", type=Path, required=True)

    stack = sub.add_parser("stack", help="fuse grayscale slices into an all-in-focus image")
    stack.add_argument("images", nargs="+", help="slice paths or glob patterns")
    stack.add_argument(
        "--focus", default=None, help="comma-separated focus positions in input order"
    )
    stack.add_argument("--no-align", action="store_true", help="skip ECC alignment")
    stack.add_argument("--out", type=Path, required=True)

    bench = sub.add_parser("bench", help="run the synthetic benchmark")
    bench.add_argument("--size", type=int, default=128)
    bench.add_argument("--slices", type=int, default=5)
    bench.add_argument("--seeds", type=int, default=3, help="number of seeds, starting at 0")
    bench.add_argument("--max-sigma", type=float, default=4.0)
    bench.add_argument("--noise", type=float, default=0.005)
    bench.add_argument(
        "--misalign",
        action="store_true",
        help="warp slices by a known translation and scale, then report PSNR with alignment off and on",
    )
    bench.add_argument(
        "--border",
        type=int,
        default=4,
        help="pixels ignored on each side when --misalign is set (default: 4)",
    )
    return parser


def _cmd_synth(args: argparse.Namespace) -> int:
    """Write synthetic slices and the ground truth."""
    st = make_stack(
        size=args.size,
        n_slices=args.slices,
        seed=args.seed,
        max_sigma=args.max_sigma,
        noise_std=args.noise,
    )
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    for k in range(st.images.shape[0]):
        cv2.imwrite(str(out / f"slice_{k:02d}.png"), _to_u8(st.images[k]))
    np.savez(out / "ground_truth.npz", sharp=st.sharp, depth=st.depth, focus=st.focus)
    print(f"wrote {len(st.images)} slices and ground_truth.npz to {out}")
    return 0


def _cmd_stack(args: argparse.Namespace) -> int:
    """Fuse the input slices and write the results."""
    paths = _expand(args.images)
    if len(paths) < 2:
        raise SystemExit("stack needs at least two images")
    frames: list[NDArray[np.float32]] = []
    for path in paths:
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise SystemExit(f"cannot read image: {path}")
        frames.append(img.astype(np.float32) / 255.0)
    if len({f.shape for f in frames}) != 1:
        raise SystemExit("all images must have the same size")
    focus: list[float] | None = None
    if args.focus is not None:
        focus = [float(v) for v in args.focus.split(",")]
        if len(focus) != len(frames):
            raise SystemExit("--focus needs one value per image, in sorted input order")
    res = stack_images(np.stack(frames), focus=focus, align=not args.no_align)
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "fused_argmax.png"), _to_u8(res.fused_argmax))
    cv2.imwrite(str(out / "fused_laplacian.png"), _to_u8(res.fused_laplacian))
    if res.depth is not None:
        np.save(out / "depth.npy", res.depth)
        cv2.imwrite(str(out / "depth.png"), _to_u8(res.depth))
    print(f"fused {len(frames)} slices into {out}")
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    """Run the benchmark and print the markdown table."""
    rows, means = run_benchmark(
        range(args.seeds),
        size=args.size,
        n_slices=args.slices,
        max_sigma=args.max_sigma,
        noise_std=args.noise,
        misalign=args.misalign,
        border=args.border,
    )
    keys = MISALIGN_METRIC_KEYS if args.misalign else None
    print(format_markdown(rows, means, keys=keys))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``focus-stack`` command. Returns the exit status."""
    args = _build_parser().parse_args(argv)
    handlers: dict[str, Callable[[argparse.Namespace], int]] = {
        "synth": _cmd_synth,
        "stack": _cmd_stack,
        "bench": _cmd_bench,
    }
    return handlers[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
