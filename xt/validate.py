"""Sanity check: does team xT added per match track team xG per match?"""
import sqlite3
import sys

import numpy as np
import pandas as pd

from .model import fit_grid, zones_from_frame


def team_match_table(con):
    moves = pd.read_sql("SELECT * FROM moves", con)
    shots = pd.read_sql("SELECT * FROM shots", con)
    ms, me, sz = zones_from_frame(moves, shots)
    xt = fit_grid(ms, me, moves["completed"].to_numpy(), sz, shots["xg"].to_numpy())
    moves["gain"] = np.where(moves["completed"] == 1, xt[me] - xt[ms], 0.0)
    a = moves.groupby(["match_id", "team"], as_index=False)["gain"].sum()
    b = shots.groupby(["match_id", "team"], as_index=False)["xg"].sum()
    return a.merge(b, on=["match_id", "team"], how="left").fillna({"xg": 0.0})


if __name__ == "__main__":
    t = team_match_table(sqlite3.connect(sys.argv[1]))
    r = np.corrcoef(t["gain"], t["xg"])[0, 1]
    print(f"team-matches: {len(t)}  Pearson r (xT added vs open-play xG): {r:.3f}")
