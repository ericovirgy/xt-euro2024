"""Out-of-sample validation with match-level cross-validation.

No test match contributes to the grid (or baseline) used to evaluate it.

1. State value: does the value of the zone where an action starts anticipate the xG the
   same team creates later in that possession? Compared with an x-coordinate-only value
   and with a constant.
2. Team-match association: xT added against open-play xG of the same team in the same
   match. Both come from the same match, so this is association, not prediction.
3. Group stage to knockout: the only forward-looking test the data allows (16 teams).
"""

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from .config import CV_FOLDS, SEED
from .model import fit_grid, move_gain, open_play_shots, zones_from_frame
from .pitch import NX


def match_folds(match_ids, k=CV_FOLDS, seed=SEED):
    ids = np.sort(np.unique(match_ids))
    np.random.default_rng(seed).shuffle(ids)
    return [set(part.tolist()) for part in np.array_split(ids, k)]


def later_possession_xg(moves, shots):
    """For each move, xG of the same team's shots later in the same possession."""
    keys = ["match_id", "team", "possession"]
    events = pd.concat(
        [
            moves[[*keys, "idx"]].assign(xg=0.0, row=np.arange(len(moves))),
            shots[[*keys, "idx", "xg"]].assign(row=-1),
        ],
        ignore_index=True,
    )
    events = events.sort_values([*keys, "idx"], ascending=[True, True, True, False])
    events["later"] = events.groupby(keys)["xg"].cumsum()
    out = np.zeros(len(moves))
    is_move = events["row"] >= 0
    out[events.loc[is_move, "row"].to_numpy()] = events.loc[is_move, "later"].to_numpy()
    return np.minimum(out, 1.0)


def _scores(pred, target, constant):
    return {
        "pearson": float(pearsonr(pred, target)[0]),
        "spearman": float(spearmanr(pred, target)[0]),
        "mse": float(np.mean((pred - target) ** 2)),
        "skill_vs_constant": float(
            1 - np.mean((pred - target) ** 2) / np.mean((constant - target) ** 2)
        ),
    }


def _team_match(moves, shots, gain):
    base = moves.assign(
        gain=gain,
        completed_moves=moves["completed"],
        deep=((moves["completed"] == 1) & (moves["x0"] < 80) & (moves["x1"] >= 80)).astype(int),
    )
    a = base.groupby(["match_id", "team"])[["gain", "completed_moves", "deep"]].sum()
    b = shots.groupby(["match_id", "team"])["xg"].sum()
    return a.join(b).fillna({"xg": 0.0}).reset_index()


def cross_validate(moves, shots, k=CV_FOLDS, seed=SEED):
    """Return (per-fold rows, out-of-fold team-match table)."""
    moves = moves.reset_index(drop=True)
    shots = open_play_shots(shots).reset_index(drop=True)
    target = later_possession_xg(moves, shots)
    ms, me, sz = zones_from_frame(moves, shots)
    ok = moves["completed"].to_numpy()
    column = ms % NX
    rows, oof_state, oof_team = [], [], []
    for fold, test_ids in enumerate(match_folds(moves["match_id"], k, seed), start=1):
        test = moves["match_id"].isin(test_ids).to_numpy()
        s_test = shots["match_id"].isin(test_ids).to_numpy()
        train = ~test
        grid = fit_grid(
            ms[train], me[train], ok[train], sz[~s_test], shots["xg"].to_numpy()[~s_test]
        )
        constant = target[train].mean()
        x_value = (
            pd.Series(target[train])
            .groupby(column[train])
            .mean()
            .reindex(range(NX), fill_value=constant)
            .to_numpy()
        )
        gain = move_gain(ok, ms, me, grid)
        for split, mask, smask in (("train", train, ~s_test), ("test", test, s_test)):
            for model, pred in (("xT grid", grid[ms]), ("x coordinate only", x_value[column])):
                rows.append(
                    {
                        "test": "state value",
                        "fold": fold,
                        "split": split,
                        "model": model,
                        "n": int(mask.sum()),
                        **_scores(pred[mask], target[mask], constant),
                    }
                )
            table = _team_match(moves[mask], shots[smask], gain[mask])
            for model, col in (
                ("xT added", "gain"),
                ("completed moves", "completed_moves"),
                ("final third entries", "deep"),
            ):
                rows.append(
                    {
                        "test": "team-match association",
                        "fold": fold,
                        "split": split,
                        "model": model,
                        "n": len(table),
                        "pearson": float(pearsonr(table[col], table["xg"])[0]),
                        "spearman": float(spearmanr(table[col], table["xg"])[0]),
                    }
                )
            if split == "test":
                oof_team.append(table.assign(fold=fold))
        oof_state.append(
            pd.DataFrame(
                {
                    "xT grid": grid[ms][test],
                    "x coordinate only": x_value[column][test],
                    "target": target[test],
                    "constant": constant,
                }
            )
        )
    state = pd.concat(oof_state, ignore_index=True)
    team = pd.concat(oof_team, ignore_index=True)
    for model in ("xT grid", "x coordinate only"):
        rows.append(
            {
                "test": "state value",
                "fold": 0,
                "split": "pooled test",
                "model": model,
                "n": len(state),
                **_scores(
                    state[model].to_numpy(),
                    state["target"].to_numpy(),
                    state["constant"].to_numpy(),
                ),
            }
        )
    for model, col in (
        ("xT added", "gain"),
        ("completed moves", "completed_moves"),
        ("final third entries", "deep"),
    ):
        rows.append(
            {
                "test": "team-match association",
                "fold": 0,
                "split": "pooled test",
                "model": model,
                "n": len(team),
                "pearson": float(pearsonr(team[col], team["xg"])[0]),
                "spearman": float(spearmanr(team[col], team["xg"])[0]),
            }
        )
    return pd.DataFrame(rows), team


def knockout_prediction(moves, shots, matches):
    """Group-stage team averages against knockout-stage open-play xG per match."""
    shots = open_play_shots(shots)
    group = set(matches.loc[matches["stage"] == "Group Stage", "match_id"])
    g_moves, g_shots = moves[moves["match_id"].isin(group)], shots[shots["match_id"].isin(group)]
    ms, me, sz = zones_from_frame(g_moves, g_shots)
    ok = g_moves["completed"].to_numpy()
    grid = fit_grid(ms, me, ok, sz, g_shots["xg"].to_numpy())
    train = _team_match(g_moves, g_shots, move_gain(ok, ms, me, grid))
    train = train.groupby("team")[["gain", "completed_moves", "deep", "xg"]].mean()
    later = shots[~shots["match_id"].isin(group)].groupby(["match_id", "team"])["xg"].sum()
    later = later.groupby("team").mean()
    teams = train.index.intersection(later.index)
    rows = []
    for model, col in (
        ("xT added", "gain"),
        ("completed moves", "completed_moves"),
        ("final third entries", "deep"),
        ("open-play xG", "xg"),
    ):
        rows.append(
            {
                "predictor": model,
                "teams": len(teams),
                "pearson": float(pearsonr(train.loc[teams, col], later.loc[teams])[0]),
                "spearman": float(spearmanr(train.loc[teams, col], later.loc[teams])[0]),
            }
        )
    return pd.DataFrame(rows)
