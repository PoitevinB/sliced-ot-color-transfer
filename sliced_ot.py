"""Sliced optimal transport between point clouds, used for color transfer.

An image is seen as a cloud of RGB points. The source cloud is advected toward
the target cloud one random 1D slice at a time: on each slice, 1D optimal
transport simply pairs the points of equal rank (report, section 4).
"""

import numpy as np

# Valid range of 8-bit color channels.
COLOR_MIN = 0.0
COLOR_MAX = 255.0


def random_direction(dim: int, rng: np.random.Generator) -> np.ndarray:
    """Draw a direction uniformly on the unit sphere of R^dim.

    A standard Gaussian vector is isotropic, so normalizing it gives a uniform
    direction.

    Args:
        dim: Dimension of the space (3 for RGB colors).
        rng: Random generator.

    Returns:
        Unit vector of shape (dim,).
    """
    direction = rng.standard_normal(dim)
    return direction / np.linalg.norm(direction)


def match_by_rank(sorted_target_proj: np.ndarray, n_source: int) -> np.ndarray:
    """Return the target projection paired with each source rank.

    1D optimal transport between two uniform point sets pairs the points of
    equal rank. When both sets have the same size, the sorted target is
    returned unchanged. Otherwise, source ranks are mapped proportionally onto
    target ranks and the sorted target values are linearly interpolated: an
    approximation of partial transport for images of different sizes.

    Args:
        sorted_target_proj: Target projections in increasing order, shape (m,).
        n_source: Number of source points n.

    Returns:
        Target projection paired with each source rank 0..n-1, shape (n,).
    """
    n_target = sorted_target_proj.size
    # Source rank k maps to target position k * (m - 1) / (n - 1), so the first
    # and last points of both sets are always paired together.
    target_positions = np.linspace(0, n_target - 1, n_source)
    return np.interp(target_positions, np.arange(n_target), sorted_target_proj)


def sliced_transport_step(
    source: np.ndarray, target: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Advect the source cloud along one random direction (one slice).

    One iteration of the algorithm of the report (section 4.2): on the drawn
    direction theta, the source point of rank k moves along theta by the gap
    between its projection and the target projection of the same rank.

    Args:
        source: Source points, shape (n, d).
        target: Target points, shape (m, d); m may differ from n.
        rng: Random generator used to draw the direction.

    Returns:
        Advected source points, shape (n, d), clipped to the color range.
    """
    theta = random_direction(source.shape[1], rng)
    source_proj = source @ theta
    sorted_target_proj = np.sort(target @ theta)

    source_order = np.argsort(source_proj)
    matched_target_proj = match_by_rank(sorted_target_proj, source.shape[0])

    # Vectorized form of the report's loop over k: the source point of rank k
    # (index source_order[k]) moves by "target of rank k - its own projection".
    # Target minus source, so points move toward the target (the exercise
    # statement writes <x - y, theta>, which taken literally moves them away).
    displacement = np.empty_like(source_proj)
    displacement[source_order] = matched_target_proj - source_proj[source_order]
    advected = source + displacement[:, np.newaxis] * theta

    # A slice can push colors slightly outside [0, 255]; without clipping they
    # wrap around when converted back to uint8 (e.g. 256 -> 0) and show up as
    # aberrant pixels.
    return np.clip(advected, COLOR_MIN, COLOR_MAX)


def estimate_sw2(
    source: np.ndarray,
    target: np.ndarray,
    n_directions: int,
    rng: np.random.Generator,
) -> float:
    """Estimate the sliced Wasserstein energy SW^2 between two point clouds.

    Monte Carlo average over random directions of the sum, over points, of the
    squared gap between sorted projections. There is no 1/n factor, to match
    the energy used in the report's derivation.

    Args:
        source: Source points, shape (n, d).
        target: Target points, shape (m, d).
        n_directions: Number of random directions averaged.
        rng: Random generator used to draw the directions.

    Returns:
        Estimated SW^2.
    """
    total = 0.0
    for _ in range(n_directions):
        theta = random_direction(source.shape[1], rng)
        sorted_source_proj = np.sort(source @ theta)
        matched_target_proj = match_by_rank(np.sort(target @ theta), source.shape[0])
        total += np.sum((sorted_source_proj - matched_target_proj) ** 2)
    return float(total / n_directions)
