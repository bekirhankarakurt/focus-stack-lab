"""Focus stacking, Laplacian pyramid fusion and coarse depth-from-focus.

The package works on grayscale float images in [0, 1] and depends only on numpy
and opencv-python-headless. See the individual modules for details.
"""

from focus_stack.align import align_stack
from focus_stack.bench import format_markdown, run_benchmark
from focus_stack.depth import depth_from_focus
from focus_stack.fuse import fuse_argmax, fuse_laplacian
from focus_stack.metrics import depth_mae, psnr
from focus_stack.pipeline import StackResult, stack_images
from focus_stack.sharpness import sharpness_map, sharpness_stack
from focus_stack.synth import SyntheticStack, apply_misalignment, make_stack, render_slices

__version__ = "0.1.0"

__all__ = [
    "StackResult",
    "SyntheticStack",
    "__version__",
    "align_stack",
    "apply_misalignment",
    "depth_from_focus",
    "depth_mae",
    "format_markdown",
    "fuse_argmax",
    "fuse_laplacian",
    "make_stack",
    "psnr",
    "render_slices",
    "run_benchmark",
    "sharpness_map",
    "sharpness_stack",
    "stack_images",
]
