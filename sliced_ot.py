"""Sliced optimal transport between point clouds, used for color transfer.

An image is seen as a cloud of RGB points. The source cloud is advected toward
the target cloud one random 1D slice at a time: on each slice, 1D optimal
transport simply pairs the points of equal rank (report, section 4).
"""

import numpy as np

# Valid range of 8-bit color channels.
COLOR_MIN = 0.0
COLOR_MAX = 255.0


def random_directions(
    n_directions: int, dim: int, rng: np.random.Generator
) -> np.ndarray:
    """Draw directions uniformly on the unit sphere of R^dim.

    A standard Gaussian vector is isotropic, so normalizing it gives a uniform
    direction.

    Args:
        n_directions: Number of directions K.
        dim: Dimension of the space (3 for RGB colors).
        rng: Random generator.

    Returns:
        Unit vectors, one per row, shape (K, dim).
    """
    directions = rng.standard_normal((n_directions, dim))
    return directions / np.linalg.norm(directions, axis=1, keepdims=True)


def match_by_rank(sorted_target_proj: np.ndarray, n_source: int) -> np.ndarray:
    """Return the target projection paired with each source rank.

    1D optimal transport between two uniform point sets of the same size pairs
    the points of equal rank, so the sorted target is returned unchanged.
    Otherwise, source ranks are mapped proportionally onto target ranks and the
    sorted target values are linearly interpolated, a simple stand-in for the
    partial transport suggested by the exercise for images of different sizes.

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
    theta = random_directions(1, source.shape[1], rng)[0]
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


def matched_target_projections(
    target: np.ndarray, directions: np.ndarray, n_source: int
) -> np.ndarray:
    """Sort the target projections on each direction and pair them with source ranks.

    Depends only on the target and the directions: when SW^2 is tracked on
    fixed directions, compute it once and reuse it for every estimate.

    Args:
        target: Target points, shape (m, d).
        directions: Unit vectors, shape (K, d).
        n_source: Number of source points n.

    Returns:
        Target projection paired with each source rank, per direction,
        shape (K, n).
    """
    sorted_target_proj = np.sort(directions @ target.T, axis=1)
    return np.stack([match_by_rank(row, n_source) for row in sorted_target_proj])


def estimate_sw2(
    source: np.ndarray, directions: np.ndarray, matched_target_proj: np.ndarray
) -> float:
    """Estimate the sliced Wasserstein energy SW^2 on the given directions.

    Monte Carlo average over the directions of the sum, over points, of the
    squared gap between sorted projections. There is no 1/n factor, to match
    the energy used in the report's derivation.

    Args:
        source: Source points, shape (n, d).
        directions: Unit vectors, shape (K, d).
        matched_target_proj: Output of matched_target_projections for these
            directions, shape (K, n).

    Returns:
        Estimated SW^2.
    """
    sorted_source_proj = np.sort(directions @ source.T, axis=1)
    squared_gaps = (sorted_source_proj - matched_target_proj) ** 2
    return float(squared_gaps.sum() / directions.shape[0])
