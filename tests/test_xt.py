import numpy as np

from xt.model import fit_grid
from xt.pitch import NX, NY, NZONES, zone_index


def test_zone_index_corners_and_clipping():
    assert zone_index(0, 0) == 0
    assert zone_index(120, 80) == NZONES - 1  # upper bound is clipped into the last zone
    assert zone_index(119.9, 0) == NX - 1
    assert zone_index(0, 79.9) == (NY - 1) * NX


def test_xt_zero_without_shots():
    xt = fit_grid(
        np.array([0, 1]), np.array([1, 2]), np.array([1, 1]), np.array([], dtype=int), np.array([])
    )
    assert np.all(xt == 0)


def test_xt_closed_form():
    # one shot (xG 0.5) and one completed move to itself: xt = 0.25 + 0.5 * xt = 0.5
    xt = fit_grid(np.array([1]), np.array([1]), np.array([1]), np.array([1]), np.array([0.5]))
    assert abs(xt[1] - 0.5) < 1e-6


def test_failed_passes_lower_value():
    sz, xg = np.array([1]), np.array([0.5])
    good = fit_grid(np.array([1, 1]), np.array([1, 1]), np.array([1, 1]), sz, xg)
    bad = fit_grid(np.array([1, 1]), np.array([1, 1]), np.array([1, 0]), sz, xg)
    assert bad[1] < good[1]


def test_bootstrap_weights_equal_duplication():
    rng = np.random.default_rng(0)
    ms, me = rng.integers(0, NZONES, 200), rng.integers(0, NZONES, 200)
    ok, sz, xg = rng.integers(0, 2, 200), rng.integers(0, NZONES, 20), rng.random(20) * 0.3
    w = np.ones(200)
    w[:50] = 2
    a = fit_grid(ms, me, ok, sz, xg, weights_move=w)
    b = fit_grid(np.r_[ms, ms[:50]], np.r_[me, me[:50]], np.r_[ok, ok[:50]], sz, xg)
    assert np.allclose(a, b)
