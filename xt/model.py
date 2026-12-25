"""Expected Threat grid (Singh, 2018) fitted by value iteration.

xT(z) = s(z) * g(z) + m(z) * sum_z' T(z -> z') * xT(z')

  s(z): share of actions starting in z that are shots
  g(z): mean StatsBomb xG of open-play shots from z
  m(z): 1 - s(z)
  T:    transition probabilities over all moves from z (a failed pass goes nowhere,
        so it removes probability mass and lowers the zone's value)
"""

import numpy as np

from .pitch import NZONES, zone_index

OPEN_PLAY_EXCLUDED_SHOTS = ("Penalty", "Free Kick", "Corner", "Kick Off")


def fit_grid(
    move_start,
    move_end,
    move_ok,
    shot_zone,
    shot_xg,
    weights_move=None,
    weights_shot=None,
    tol=1e-9,
    max_iter=500,
):
    """Fit the xT grid. Optional per-row weights support bootstrap resampling."""
    wm = np.ones(len(move_start)) if weights_move is None else weights_move
    ws = np.ones(len(shot_zone)) if weights_shot is None else weights_shot

    n_moves = np.bincount(move_start, weights=wm, minlength=NZONES)
    n_shots = np.bincount(shot_zone, weights=ws, minlength=NZONES)
    xg_sum = np.bincount(shot_zone, weights=ws * shot_xg, minlength=NZONES)

    total = n_moves + n_shots
    s = np.divide(n_shots, total, out=np.zeros(NZONES), where=total > 0)
    m = np.divide(n_moves, total, out=np.zeros(NZONES), where=total > 0)
    g = np.divide(xg_sum, n_shots, out=np.zeros(NZONES), where=n_shots > 0)

    ok = move_ok.astype(bool)
    flat = move_start[ok] * NZONES + move_end[ok]
    counts = np.bincount(flat, weights=wm[ok], minlength=NZONES * NZONES).reshape(NZONES, NZONES)
    T = np.divide(counts, n_moves[:, None], out=np.zeros_like(counts), where=n_moves[:, None] > 0)

    xt = np.zeros(NZONES)
    for _ in range(max_iter):
        new = s * g + m * (T @ xt)
        done = np.max(np.abs(new - xt)) < tol
        xt = new
        if done:
            break
    return xt


def open_play_shots(shots):
    return shots[~shots["shot_type"].isin(OPEN_PLAY_EXCLUDED_SHOTS)]


def zones_from_frame(moves, shots):
    ms = zone_index(moves["x0"].to_numpy(), moves["y0"].to_numpy())
    me = zone_index(moves["x1"].to_numpy(), moves["y1"].to_numpy())
    sz = zone_index(shots["x"].to_numpy(), shots["y"].to_numpy())
    return ms, me, sz


def move_gain(completed, start_zone, end_zone, xt):
    """xT added by each move; failed moves add nothing."""
    return np.where(completed == 1, xt[end_zone] - xt[start_zone], 0.0)
