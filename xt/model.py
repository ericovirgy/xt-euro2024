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


def fit_grid(move_start, move_end, move_ok, shot_zone, shot_xg, weights_move=None,
             weights_shot=None, tol=1e-9, max_iter=500):
    """Fit the xT grid. Optional per-row weights support bootstrap resampling."""
    wm = np.ones(len(move_start)) if weights_move is None else weights_move
    ws = np.ones(len(shot_zone)) if weights_shot is None else weights_shot

    n_moves = np.bincount(move_start, weights=wm, minlength=NZONES)
    n_shots = np.bincount(shot_zone, weights=ws, minlength=NZONES)
    xg_sum = np.bincount(shot_zone, weights=ws * shot_xg, minlength=NZONES)

    total = n_moves + n_shots
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.where(total > 0, n_shots / total, 0.0)
        m = np.where(total > 0, n_moves / total, 0.0)
        g = np.where(n_shots > 0, xg_sum / n_shots, 0.0)

    ok = move_ok.astype(bool)
    counts = np.zeros((NZONES, NZONES))
    np.add.at(counts, (move_start[ok], move_end[ok]), wm[ok])
    with np.errstate(divide="ignore", invalid="ignore"):
        T = np.where(n_moves[:, None] > 0, counts / n_moves[:, None], 0.0)

    xt = np.zeros(NZONES)
    for _ in range(max_iter):
        new = s * g + m * (T @ xt)
        if np.max(np.abs(new - xt)) < tol:
            xt = new
            break
        xt = new
    return xt


def zones_from_frame(moves, shots):
    ms = zone_index(moves["x0"].to_numpy(), moves["y0"].to_numpy())
    me = zone_index(moves["x1"].to_numpy(), moves["y1"].to_numpy())
    sz = zone_index(shots["x"].to_numpy(), shots["y"].to_numpy())
    return ms, me, sz
