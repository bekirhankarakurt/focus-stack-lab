"""Write docs/results.png from one synthetic focal stack.

The figure shows a near-focus slice, a far-focus slice, argmax fusion,
Laplacian pyramid fusion, the true depth map and the estimated depth map.
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from focus_stack.pipeline import stack_images
from focus_stack.synth import make_stack

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "results.png"


def main() -> None:
    """Render the six-panel figure and save it under docs/."""
    st = make_stack(size=192, n_slices=7, seed=0)
    res = stack_images(st.images, focus=st.focus, align=False)
    if res.depth is None:
        raise RuntimeError("depth map missing from pipeline result")

    near = st.images[3]
    far = st.images[0]
    panels = [
        (near, "Near-focus slice", "gray", 0.0, 1.0),
        (far, "Far-focus slice", "gray", 0.0, 1.0),
        (res.fused_argmax, "Argmax fusion", "gray", 0.0, 1.0),
        (res.fused_laplacian, "Laplacian pyramid fusion", "gray", 0.0, 1.0),
        (st.depth, "True depth", "viridis", 0.0, 1.0),
        (res.depth, "Estimated depth", "viridis", 0.0, 1.0),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(9.6, 6.4), constrained_layout=True)
    for ax, (img, title, cmap, vmin, vmax) in zip(axes.ravel(), panels, strict=True):
        ax.imshow(np.asarray(img), cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Synthetic focal stack, seed 0, 192 px, 7 slices")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=120)
    plt.close(fig)
    size_kb = OUT.stat().st_size / 1024.0
    print(f"wrote {OUT} ({size_kb:.1f} KiB)")
    if OUT.stat().st_size >= 1_000_000:
        raise SystemExit("docs/results.png is 1 MB or larger")


if __name__ == "__main__":
    main()
