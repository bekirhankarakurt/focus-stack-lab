# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Changed
- Laplacian pyramid fusion raises sharpness to `weight_power` (default 12) before building the Gaussian-pyramid weights, so blurred slices contribute less to the blend.

### Added
- `bench --misalign` warps each non-reference slice by a known translation and scale and reports PSNR with alignment off and on, ignoring a 4-pixel border.
- `scripts/make_figures.py` writes `docs/results.png` from one synthetic stack.

## [0.1.0] - 2026-12-10

### Added
- Synthetic focal-stack generator with a known sharp scene, depth map, depth-dependent blur and noise.
- Sharpness measure based on windowed absolute Laplacian response.
- Argmax fusion and Laplacian pyramid fusion of aligned slices.
- ECC affine alignment of slices to a reference slice.
- Coarse depth-from-focus map.
- PSNR and depth MAE metrics, and a synthetic benchmark with a markdown report.
- `focus-stack` command with `synth`, `stack` and `bench` subcommands.
- pytest suite, ruff and mypy configuration, and a GitHub Actions workflow.
