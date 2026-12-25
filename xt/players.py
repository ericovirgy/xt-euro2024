"""Player xT added per 90 with bootstrap uncertainty (resampling matches)."""
import numpy as np
import pandas as pd

from .model import fit_grid, zones_from_frame


def prepare(con):
    moves = pd.read_sql("SELECT * FROM moves", con)
    shots = pd.read_sql("SELECT * FROM shots", con)
    apps = pd.read_sql("SELECT * FROM appearances", con)
    return moves, shots, apps


def player_value_per_match(moves, xt, ms, me):
    """xT added by completed moves, summed per (match, player)."""
    gain = np.where(moves["completed"].to_numpy() == 1, xt[me] - xt[ms], 0.0)
    df = pd.DataFrame({"match_id": moves["match_id"], "player_id": moves["player_id"], "gain": gain})
    return df.groupby(["match_id", "player_id"], as_index=False)["gain"].sum()


def run(con, n_boot=200, min_minutes=270, seed=7):
    moves, shots, apps = prepare(con)
    ms, me, sz = zones_from_frame(moves, shots)
    match_ids = np.sort(moves["match_id"].unique())
    m_idx = np.searchsorted(match_ids, moves["match_id"].to_numpy())
    s_idx = np.searchsorted(match_ids, shots["match_id"].to_numpy())
    ok = moves["completed"].to_numpy()
    xg = shots["xg"].to_numpy()

    xt = fit_grid(ms, me, ok, sz, xg)

    players = (apps.groupby("player_id")
               .agg(player=("player", "first"), team=("team", "first"),
                    position=("position", lambda s: s.mode().iat[0] if s.notna().any() else None),
                    minutes=("minutes", "sum"), matches=("match_id", "nunique"))
               .reset_index())
    pid_index = {p: i for i, p in enumerate(players["player_id"])}

    # Per-match matrices: gain and minutes by player, rows = matches
    n_p, n_m = len(players), len(match_ids)
    mins_mat = np.zeros((n_m, n_p))
    for r in apps.itertuples():
        mins_mat[np.searchsorted(match_ids, r.match_id), pid_index[r.player_id]] += r.minutes

    def gain_matrix(xt_grid):
        pm = player_value_per_match(moves, xt_grid, ms, me)
        mat = np.zeros((n_m, n_p))
        for r in pm.itertuples():
            j = pid_index.get(r.player_id)
            if j is not None:
                mat[np.searchsorted(match_ids, r.match_id), j] = r.gain
        return mat

    gain_mat = gain_matrix(xt)
    tot_gain, tot_min = gain_mat.sum(0), mins_mat.sum(0)
    players["xt_added"] = tot_gain
    with np.errstate(divide="ignore", invalid="ignore"):
        players["xt_per90"] = np.where(tot_min > 0, tot_gain / tot_min * 90, np.nan)

    rng = np.random.default_rng(seed)
    boots = np.full((n_boot, n_p), np.nan)
    # Gain depends on the grid, so refit the grid in each resample and recompute gains.
    for b in range(n_boot):
        counts = rng.multinomial(n_m, np.ones(n_m) / n_m)
        xt_b = fit_grid(ms, me, ok, sz, xg, weights_move=counts[m_idx].astype(float),
                        weights_shot=counts[s_idx].astype(float))
        g = (counts[:, None] * gain_matrix(xt_b)).sum(0)
        mn = (counts[:, None] * mins_mat).sum(0)
        with np.errstate(divide="ignore", invalid="ignore"):
            boots[b] = np.where(mn > 0, g / mn * 90, np.nan)
    players["ci_low"] = np.nanpercentile(boots, 5, axis=0)
    players["ci_high"] = np.nanpercentile(boots, 95, axis=0)

    out = players[players["minutes"] >= min_minutes].copy()
    out["pct_in_position"] = out.groupby("position")["xt_per90"].rank(pct=True) * 100
    return xt, out.sort_values("xt_per90", ascending=False).reset_index(drop=True)
