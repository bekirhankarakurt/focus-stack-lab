# focus-stack-lab

[![CI](https://github.com/bekirhankarakurt/focus-stack-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/bekirhankarakurt/focus-stack-lab/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Focus stacking for macro, PCB and microscope photography: align several photos taken at
different focus distances, fuse them into one all-in-focus image, and get a coarse depth
map from the same stack. It is useful when a single photo cannot keep the whole subject
sharp, and it runs offline on the CPU with numpy and OpenCV only.

## Results

Produced by `focus-stack bench --size 128 --slices 5 --seeds 3` (see Usage below). **All numbers are to be measured:
the benchmark has not been executed yet.**

| Metric (synthetic, 5 slices, 128 px, 3 seeds) | Value |
|---|---|
| PSNR, single mid-focus slice vs sharp truth | to be measured |
| PSNR, per-pixel argmax fusion vs sharp truth | to be measured |
| PSNR, Laplacian pyramid fusion vs sharp truth | to be measured |
| Mean absolute depth error (normalised depth units) | to be measured |
| Runtime per 128 px stack on CPU | to be measured |

The demo images under `docs/` are not committed yet; they are to be generated with
`focus-stack synth` and `focus-stack stack` and committed afterwards.

## How it works

1. **Alignment (optional).** Each slice is registered to the middle slice with OpenCV's
   ECC maximisation under an affine model (translation and scale, plus shear and small
   rotation). If ECC does not converge, the slice is left unchanged.
2. **Sharpness.** `S(x) = G_sigma * |Laplacian(I)|(x)`: the absolute Laplacian response
   averaged in a Gaussian window, so it measures local high-frequency energy.
3. **Argmax fusion.** `F(x) = I_{k*(x)}(x)` with `k*(x) = argmax_k S_k(x)`.
4. **Laplacian pyramid fusion.** Each slice gives a Laplacian pyramid `L_l(I_k)`. The
   weights `W_k` are the Gaussian pyramid of `S_k + 1e-8`, normalised over `k` at every
   level. The blended pyramid `sum_k W_k,l * L_l(I_k)` is collapsed back to full size.
   With identical inputs the output equals the input.
5. **Coarse depth-from-focus.** `D(x) = f_{k*(x)}`, the focus position of the sharpest
   slice. Its resolution is the slice spacing `1 / (N - 1)`.
6. **Synthetic stacks.** A textured scene `I` and a smooth depth field `z(x)` in [0, 1] are
   generated from a seed. Slice `k` at focus `f_k` uses blur `sigma(x) = max_sigma * |z(x) - f_k|`
   and additive Gaussian noise. The benchmark compares against `I` and `z`.

## Usage

```bash
pip install -e ".[dev]"

focus-stack synth --size 128 --slices 5 --seed 0 --out runs/synth
focus-stack stack "runs/synth/slice_*.png" --focus 0,0.25,0.5,0.75,1 --out runs/result
focus-stack bench --size 128 --slices 5 --seeds 3
```

`stack` uses the sorted input order as the focus order. Use `--no-align` to skip ECC.
The output of `bench` is a markdown table, for example:

```
| seed | psnr_single_slice | psnr_argmax | psnr_laplacian | depth_mae |
```

Sample output lines are not included because the benchmark has not been run yet.

## Project tree

```
focus-stack-lab/
  src/focus_stack/
    align.py       ECC affine alignment
    bench.py       synthetic benchmark and markdown report
    cli.py         synth / stack / bench commands
    depth.py       coarse depth-from-focus
    fuse.py        argmax and Laplacian pyramid fusion
    metrics.py     PSNR and depth MAE
    pipeline.py    end-to-end stacking
    sharpness.py   Laplacian-energy sharpness
    synth.py       synthetic scene, depth and focal stack generator
  tests/           pytest suite (offline, fixed seeds)
  .github/workflows/ci.yml
```

## Testing

```bash
pytest -q
ruff check . && ruff format --check .
mypy src
```

Tests use tiny synthetic images and need no network or camera. Some tests compare against
independent references (for example `cv2.GaussianBlur`, analytic Laplacian of a ramp,
and hand-computed PSNR and MAE). Test run time is to be measured.

## Limitations

- Grayscale only. Colour stacks would need per-channel handling.
- Depth is coarse: one value per focus position, with no sub-slice refinement.
- The synthetic model does not include focus breathing (scale change between slices);
  the alignment step is meant for real photos but is not benchmarked.
- The sharpness measure can be fooled by sensor noise in very flat regions.

## Roadmap

- Sub-slice depth by fitting a peak to the sharpness curve.
- Colour input and a colour-aware fusion step.
- Measure the alignment step on synthetic focus breathing.
- Optional real-photo example, not required for tests.

## References

- P. J. Burt and E. H. Adelson, "The Laplacian Pyramid as a Compact Image Code", IEEE Transactions on Communications, 1983.
- P. J. Burt and E. H. Adelson, "A Multiresolution Spline with Application to Image Mosaics", ACM Transactions on Graphics, 1983.
- G. D. Evangelidis and E. Z. Psarakis, "Parametric Image Alignment Using Enhanced Correlation Coefficient Maximization", IEEE TPAMI, 2008.
- S. K. Nayar and Y. Nakagawa, "Shape from Focus", IEEE TPAMI, 1994.

Libraries: [NumPy](https://numpy.org) and [OpenCV](https://opencv.org) (headless build).

## License

MIT. See [LICENSE](LICENSE).
