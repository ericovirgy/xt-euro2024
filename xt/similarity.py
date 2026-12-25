"""Statistically similar players within a position family.

Features are shrunk per-90 values (plus pass completion) standardised within the family.
Names, teams and identifiers are never features. A distance is not a probability that two
players are interchangeable; it only orders candidates for human scouting.
"""

import numpy as np
import pandas as pd

from .metrics import LABELS, PER90, add_derived

FEATURES = (
    "xt_pass",
    "xt_carry",
    "prog_passes",
    "prog_carries",
    "box_entries",
    "passes_into_box",
    "key_passes",
    "xg_assisted",
    "shots",
    "npxg",
    "passes",
    "pass_pct",
    "dribbles",
    "tackles_int_padj",
    "pressures_padj",
    "recoveries",
    "aerials_won",
    "clearances",
)


def standardise(table):
    """z-scores within each family. Missing values are set to the family mean (z = 0)."""
    z = table.groupby("family")[list(FEATURES)].transform(
        lambda s: (s - s.mean()) / (s.std(ddof=0) or 1.0)
    )
    return z.fillna(0.0)


def _distances(matrix, vector, metric):
    if metric == "cosine":
        norm = np.linalg.norm(matrix, axis=1) * np.linalg.norm(vector)
        return 1 - (matrix @ vector) / np.where(norm == 0, 1, norm)
    return np.sqrt(((matrix - vector) ** 2).mean(axis=1))


def similar_players(table, player_id, n=8, metric="euclidean"):
    """Nearest players of the same family among the rows of `table` (eligible players)."""
    table = table.reset_index(drop=True)
    hit = table.index[table["player_id"] == player_id]
    if len(hit) == 0:
        raise KeyError(f"player {player_id} is not in the eligible pool")
    pool = table[table["family"] == table.at[hit[0], "family"]]
    z = standardise(pool)
    target = z.loc[hit[0]].to_numpy()
    dist = _distances(z.to_numpy(), target, metric)
    out = pool.assign(distance=dist)
    out["closest_on"], out["differs_on"] = "", ""
    for i in out.index:
        gap = np.abs(z.loc[i].to_numpy() - target)
        # "close on" is only informative where the reference player stands out
        distinctive = np.argsort(-np.abs(target))[:8]
        near = sorted(distinctive, key=lambda j: gap[j])[:3]
        far = np.argsort(-gap)[:3]
        out.at[i, "closest_on"] = ", ".join(LABELS[FEATURES[j]] for j in near)
        out.at[i, "differs_on"] = ", ".join(
            f"{LABELS[FEATURES[j]]} ({'more' if z.loc[i].iat[j] > target[j] else 'less'})"
            for j in far
        )
    out = out[out["player_id"] != player_id].sort_values("distance")
    return out.head(n)[
        ["player_id", "player", "team", "role", "minutes", "distance", "closest_on", "differs_on"]
    ]


def evaluate_metrics(pm, pool, min_half_minutes=135):
    """Split-half self-retrieval: does a player's other half look like him?

    For every player with enough minutes in both odd and even appearances, rank all
    same-family players' even halves by distance to his odd half. Reported value is the
    median percentile of his own rank (0 = always first, 0.5 = random).
    """
    pm = add_derived(pm)
    pm = pm[pm["minutes"] > 0].sort_values(["player_id", "match_id"])
    pm["half"] = pm.groupby("player_id").cumcount() % 2
    agg = pm.groupby(["player_id", "half"]).sum(numeric_only=True)
    agg = agg[agg["minutes"] >= min_half_minutes]
    ids = [p for p, n in agg.groupby(level=0).size().items() if n == 2]
    fam = pool.set_index("player_id")["family"]
    ids = [p for p in ids if p in fam.index]
    halves = []
    for h in (0, 1):
        a = agg.xs(h, level=1).loc[ids]
        t = pd.DataFrame({k: a[PER90[k][2]] / a["minutes"] * 90 for k in FEATURES if k in PER90})
        t["pass_pct"] = 100 * a["passes_completed"] / a["passes"].where(a["passes"] > 0)
        t["family"] = fam.loc[ids].to_numpy()
        halves.append(t[list(FEATURES) + ["family"]])
    rows = []
    for metric in ("euclidean", "cosine"):
        scores = []
        for family_name in sorted(set(halves[0]["family"])):
            a = halves[0][halves[0]["family"] == family_name]
            b = halves[1].loc[a.index]
            if len(a) < 5:
                continue
            z = standardise(pd.concat([a, b]))
            za, zb = z.iloc[: len(a)].to_numpy(), z.iloc[len(a) :].to_numpy()
            for i in range(len(a)):
                d = _distances(zb, za[i], metric)
                scores.append((d < d[i]).sum() / (len(a) - 1))
        rows.append(
            {
                "metric": metric,
                "players": len(scores),
                "median_self_rank_pct": float(np.median(scores)),
                "mean_self_rank_pct": float(np.mean(scores)),
                "random_baseline": 0.5,
            }
        )
    return pd.DataFrame(rows)
