# Sliced optimal transport color transfer

Transfers the colors of a target image onto a source image with sliced optimal transport, and animates the transport step by step.

<p align="center">
  <img src="assets/transport.gif" alt="Source image and its RGB histograms moving toward the target histograms (dashed) over 100 iterations" width="800">
</p>

| Source | Target | Result (100 iterations) |
| --- | --- | --- |
| <img src="images/pexelA-0.png" alt="Source image" width="260"> | <img src="images/pexelB-0.png" alt="Target image" width="260"> | <img src="assets/result.png" alt="Source image with the target colors" width="260"> |

## Why

Seen as clouds of points in RGB space, two images define two probability distributions, and color transfer becomes an optimal transport problem between them. Exact optimal transport between clouds of a million points is too expensive, but in one dimension it reduces to sorting. Sliced optimal transport uses this: it solves one 1D problem per random direction.

## Installation

Requires Python 3.10+ and [uv](https://docs.astral.sh/uv/). From the repository root:

```bash
uv sync
```

## Usage

```bash
uv run python color_transfer.py images/pexelA-0.png images/pexelB-0.png
```

The results are written to `outputs/`:

- `result.png`: the source image with the target colors;
- `transport.gif`: the image and its RGB histograms after each iteration, with the target histograms dashed;
- `sw2_convergence.png`: the sliced Wasserstein energy along the iterations.

Options: `--iterations N` (default 100), `--seed S` (default 0; a given seed always gives the same result) and `--output-dir DIR`. The two images may have different sizes. The default run takes about a minute on a 4-core laptop CPU (Ryzen 5 2500U).

## How it works

Each iteration draws a random direction θ, projects both point clouds onto it and sorts the projections. The source point of rank k then moves along θ until its projection equals that of the target point of rank k, which solves the 1D optimal transport on that slice exactly. Repeated over random directions, this is a stochastic gradient descent on the sliced Wasserstein energy SW²(μ, ν).

On the sample images, SW² drops by four orders of magnitude in 100 iterations, and the RMS gap between matched projections falls below one color level within 25 iterations.

<p align="center">
  <img src="assets/sw2_convergence.png" alt="SW2 energy against iterations, log scale" width="480">
</p>

Two implementation details. Colors are clipped to [0, 255] after each step, since out-of-range values would wrap around in 8-bit; this barely affects convergence. When the images have different pixel counts, each source rank is matched to the target value at the same relative position, by linear interpolation. This simple approximation replaces the partial optimal transport mentioned in the exercise.

The [report](report/report.pdf) covers the theory behind the code: Monge and Kantorovich problems, Wasserstein distances, entropic regularization and Sinkhorn's algorithm, sliced optimal transport, and the derivation of the algorithm as a stochastic gradient descent. To rebuild it from its LaTeX sources, run `latexmk -pdf report.tex` in `report/` (requires a TeX distribution such as TeX Live).

## Project structure

```
sliced_ot.py         sliced optimal transport on point clouds (NumPy only, no I/O)
color_transfer.py    command line: image I/O, transport loop, animation, convergence plot
tests/               unit tests of sliced_ot.py
images/              sample source and target images
assets/              outputs of the default run, shown above
report/              report (PDF) and its LaTeX sources
```

## Tests

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

## Context and credits

Course project from the first year of a Master's degree in applied mathematics. It follows the exercise [Color Transfer via Discrete Optimal Transport using the sliced approach](https://codimd.math.cnrs.fr/s/2eRBqV9zl) by David Coeurjolly, from the [GDR IG-RV research school on numerical optimal transport](https://github.com/dcoeurjo/transport-optimal-gdrigrv-11-2020) (2020). The sample images come from that exercise.

Main references:

- G. Peyré and M. Cuturi. *Computational Optimal Transport*. Foundations and Trends in Machine Learning, 2019.
- F. Pitié, A. C. Kokaram and R. Dahyot. *N-Dimensional Probablility Density Function Transfer and Its Application to Colour Transfer*. ICCV, 2005.
- J. Rabin, G. Peyré, J. Delon and M. Bernot. *Wasserstein Barycenter and its Application to Texture Mixing*. SSVM, 2011.

## License

MIT, see [LICENSE](LICENSE).
