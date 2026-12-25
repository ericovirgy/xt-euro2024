"""Match-level bootstrap. The xT grid is refitted in every resample."""

import numpy as np
import pandas as pd

from .config import RANK_THRESHOLDS
from .metrics import PER90, add_derived
from .model import fit_grid, move_gain, open_play_shots, zones_from_frame

XT_METRICS = ("xt_added", "xt_pass", "xt_carry")


def _player_matrix(rows, values, m_index, p_index, shape):
    flat = m_index * shape[1] + p_index
    return np.bincount(flat, weights=values[rows], minlength=shape[0] * shape[1]).reshape(shape)


def bootstrap(moves, shots, pm, n_boot, seed, min_minutes):
    """Return (intervals in long form, xT rank summary) from n_boot resamples of matches."""
    shots = open_play_shots(shots)
    ms, me, sz = zones_from_frame(moves, shots)
    ok = moves["completed"].to_numpy()
    xg = shots["xg"].to_numpy()

    match_ids = np.sort(pm["match_id"].unique())
    player_ids = np.sort(pm["player_id"].unique())
    shape = (len(match_ids), len(player_ids))
    move_m = np.searchsorted(match_ids, moves["match_id"].to_numpy())
    shot_m = np.searchsorted(match_ids, shots["match_id"].to_numpy())
    move_p = np.searchsorted(player_ids, moves["player_id"].to_numpy())
    known = np.isin(moves["player_id"].to_numpy(), player_ids)
    is_pass = moves["kind"].to_numpy() == "pass"

    pm = add_derived(pm)
    pm_m = np.searchsorted(match_ids, pm["match_id"].to_numpy())
    pm_p = np.searchsorted(player_ids, pm["player_id"].to_numpy())

    def matrix(column):
        out = np.zeros(shape)
        np.add.at(out, (pm_m, pm_p), pm[column].to_numpy(float))
        return out

    minutes = matrix("minutes")
    others = {name: matrix(num) for name, (_, _, num) in PER90.items() if name not in XT_METRICS}

    rng = np.random.default_rng(seed)
    n_m = len(match_ids)
    weights = rng.multinomial(n_m, np.ones(n_m) / n_m, size=n_boot).astype(float)
    boot_minutes = weights @ minutes
    with np.errstate(invalid="ignore", divide="ignore"):
        draws = {
            name: np.where(boot_minutes > 0, (weights @ mat) / boot_minutes * 90, np.nan)
            for name, mat in others.items()
        }
        for name in XT_METRICS:
            draws[name] = np.full((n_boot, len(player_ids)), np.nan)
        for b in range(n_boot):
            w = weights[b]
            grid = fit_grid(ms, me, ok, sz, xg, weights_move=w[move_m], weights_shot=w[shot_m])
            gain = move_gain(ok, ms, me, grid)
            for name, mask in (
                ("xt_added", known),
                ("xt_pass", known & is_pass),
                ("xt_carry", known & ~is_pass),
            ):
                mat = _player_matrix(mask, gain, move_m[mask], move_p[mask], shape)
                draws[name][b] = np.where(
                    boot_minutes[b] > 0, (w @ mat) / boot_minutes[b] * 90, np.nan
                )

    total_minutes = minutes.sum(0)
    matches = (minutes > 0).sum(0)
    keep = total_minutes >= min(RANK_THRESHOLDS)
    intervals = []
    for name, values in draws.items():
        lo95, lo90, hi90, hi95 = np.nanpercentile(values[:, keep], [2.5, 5, 95, 97.5], axis=0)
        intervals.append(
            pd.DataFrame(
                {
                    "player_id": player_ids[keep],
                    "metric": name,
                    "ci90_low": lo90,
                    "ci90_high": hi90,
                    "ci95_low": lo95,
                    "ci95_high": hi95,
                }
            )
        )

    family = (
        pm.dropna(subset=["family"])
        .groupby(["player_id", "family"])["minutes"]
        .sum()
        .reset_index()
        .sort_values("minutes")
        .groupby("player_id")["family"]
        .last()
    )
    outfield = np.array([family.get(p) not in (None, "GK") for p in player_ids])
    summaries = []
    for threshold in RANK_THRESHOLDS:
        eligible = np.flatnonzero((total_minutes >= threshold) & outfield)
        values = np.nan_to_num(draws["xt_added"][:, eligible], nan=-np.inf)
        ranks = (-values).argsort(axis=1).argsort(axis=1) + 1
        lo, mid, hi = np.percentile(ranks, [5, 50, 95], axis=0)
        summaries.append(
            pd.DataFrame(
                {
                    "player_id": player_ids[eligible],
                    "min_minutes": threshold,
                    "matches": matches[eligible],
                    "minutes": total_minutes[eligible],
                    "rank_median": mid,
                    "rank_p05": lo,
                    "rank_p95": hi,
                    "p_top10": (ranks <= 10).mean(axis=0),
                }
            )
        )
    return pd.concat(intervals, ignore_index=True), pd.concat(summaries, ignore_index=True)
