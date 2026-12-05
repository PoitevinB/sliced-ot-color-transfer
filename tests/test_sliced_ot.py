"""Tests of the sliced optimal transport core (small synthetic clouds)."""

import numpy as np
import pytest

from sliced_ot import (
    estimate_sw2,
    match_by_rank,
    random_direction,
    sliced_transport_step,
)

N_POINTS = 2000
N_ITERATIONS = 50
N_SW2_DIRECTIONS = 20
SEED = 0


def make_cloud(n_points: int, low: float, high: float, seed: int) -> np.ndarray:
    """Draw a uniform 3D point cloud in [low, high]^3."""
    return np.random.default_rng(seed).uniform(low, high, size=(n_points, 3))


def run_iterations(
    source: np.ndarray, target: np.ndarray, n_iterations: int, seed: int
) -> np.ndarray:
    """Apply n_iterations transport steps with a generator seeded by seed."""
    rng = np.random.default_rng(seed)
    current = source
    for _ in range(n_iterations):
        current = sliced_transport_step(current, target, rng)
    return current


def test_random_direction_has_unit_norm() -> None:
    direction = random_direction(3, np.random.default_rng(SEED))
    assert direction.shape == (3,)
    assert np.linalg.norm(direction) == pytest.approx(1.0)


def test_match_by_rank_returns_target_unchanged_for_equal_sizes() -> None:
    sorted_target = np.sort(np.random.default_rng(SEED).uniform(size=100))
    np.testing.assert_array_equal(match_by_rank(sorted_target, 100), sorted_target)


def test_match_by_rank_pairs_extremes_for_different_sizes() -> None:
    sorted_target = np.sort(np.random.default_rng(SEED).uniform(size=150))
    matched = match_by_rank(sorted_target, 100)
    assert matched.shape == (100,)
    assert matched[0] == sorted_target[0]
    assert matched[-1] == sorted_target[-1]
    assert np.all(np.diff(matched) >= 0)


def test_step_solves_1d_transport_on_the_drawn_slice() -> None:
    # Clouds far from the color bounds, so that clipping never triggers.
    source = make_cloud(N_POINTS, 100, 150, seed=1)
    target = make_cloud(N_POINTS, 105, 155, seed=2)
    # The step draws its direction first: the same seed gives the same theta.
    theta = random_direction(3, np.random.default_rng(SEED))
    advected = sliced_transport_step(source, target, np.random.default_rng(SEED))

    np.testing.assert_allclose(np.sort(advected @ theta), np.sort(target @ theta))
    # Points move only along theta: the orthogonal part of the move is zero.
    moves = advected - source
    orthogonal_part = moves - np.outer(moves @ theta, theta)
    np.testing.assert_allclose(orthogonal_part, 0, atol=1e-9)


def test_sw2_is_zero_for_identical_clouds() -> None:
    cloud = make_cloud(N_POINTS, 0, 255, seed=1)
    sw2 = estimate_sw2(cloud, cloud, N_SW2_DIRECTIONS, np.random.default_rng(SEED))
    assert sw2 == 0.0


@pytest.mark.parametrize("n_target", [N_POINTS, N_POINTS // 2, 3 * N_POINTS // 2])
def test_iterations_drive_sw2_close_to_zero(n_target: int) -> None:
    source = make_cloud(N_POINTS, 0, 128, seed=1)
    target = make_cloud(n_target, 128, 255, seed=2)
    transported = run_iterations(source, target, N_ITERATIONS, seed=SEED)

    # Same seed for both estimates, so both use the same directions.
    initial = estimate_sw2(
        source, target, N_SW2_DIRECTIONS, np.random.default_rng(SEED)
    )
    final = estimate_sw2(
        transported, target, N_SW2_DIRECTIONS, np.random.default_rng(SEED)
    )
    assert final < 0.01 * initial


def test_same_seed_gives_same_result() -> None:
    source = make_cloud(N_POINTS, 0, 128, seed=1)
    target = make_cloud(N_POINTS, 128, 255, seed=2)
    first_run = run_iterations(source, target, 5, seed=SEED)
    second_run = run_iterations(source, target, 5, seed=SEED)
    np.testing.assert_array_equal(first_run, second_run)
