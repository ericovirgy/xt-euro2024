"""Player metrics: totals, per 90, percentiles within position family, shrinkage."""

import numpy as np
import pandas as pd

from .ingest import COUNT_COLUMNS

# name -> (label, category, numerator column). All are per 90 minutes.
PER90 = {
    "xt_added": ("xT added", "Progression", "xt_added"),
    "xt_pass": ("xT added by passes", "Progression", "xt_pass"),
    "xt_carry": ("xT added by carries", "Progression", "xt_carry"),
    "prog_passes": ("Progressive passes", "Progression", "prog_passes"),
    "prog_carries": ("Progressive carries", "Progression", "prog_carries"),
    "final_third_entries": ("Final third entries", "Progression", "final_third_entries"),
    "box_entries": ("Box entries", "Progression", "box_entries"),
    "key_passes": ("Key passes (shot assists)", "Creation", "key_passes"),
    "xg_assisted": ("xG assisted", "Creation", "xg_assisted"),
    "passes_into_box": ("Passes into box", "Creation", "passes_into_box"),
    "shot_involvements": ("Possessions with a shot, involved", "Creation", "shot_involvements"),
    "shots": ("Non-penalty shots", "Finishing", "shots"),
    "npxg": ("Non-penalty xG", "Finishing", "npxg"),
    "np_goals": ("Non-penalty goals", "Finishing", "np_goals"),
    "passes": ("Open-play passes", "Possession", "passes"),
    "carries": ("Carries", "Possession", "carries"),
    "dribbles": ("Dribbles attempted", "Possession", "dribbles"),
    "fouls_won": ("Fouls won", "Possession", "fouls_won"),
    "dispossessed": ("Dispossessed", "Possession", "dispossessed"),
    "tackles_int_padj": (
        "Tackles + interceptions (possession adj.)",
        "Defending",
        "tackles_int_padj",
    ),
    "pressures_padj": ("Pressures (possession adj.)", "Defending", "pressures_padj"),
    "recoveries": ("Ball recoveries", "Defending", "recoveries"),
    "aerials_won": ("Aerial duels won", "Defending", "aerials_won"),
    "clearances": ("Clearances", "Defending", "clearances"),
    "blocks": ("Blocks", "Defending", "blocks"),
}
# name -> (label, category, numerator, denominator, minimum attempts)
RATES = {
    "pass_pct": ("Pass completion %", "Possession", "passes_completed", "passes", 50),
    "dribble_pct": ("Dribble success %", "Possession", "dribbles_completed", "dribbles", 8),
    "tackle_win_pct": ("Tackles won %", "Defending", "tackles_won", "tackles", 8),
    "aerial_win_pct": ("Aerial duels won %", "Defending", "aerials_won", "aerial_duels", 8),
    "npxg_per_shot": ("xG per shot", "Finishing", "npxg", "shots", 8),
}
LABELS = {
    **{k: v[0] for k, v in PER90.items()},
    **{k: v[0] for k, v in RATES.items()},
    "finishing_delta": "Goals minus xG (total)",
}
CATEGORY = {**{k: v[1] for k, v in PER90.items()}, **{k: v[1] for k, v in RATES.items()}}
LOWER_IS_BETTER = {"dispossessed"}


def add_derived(pm):
    """Columns derived per player-match (possession adjustment and aerial attempts)."""
    pm = pm.copy()
    # Scale defensive volume to a 50/50 possession game: less ball for the opponent, more weight.
    opp = (1.0 - pm["team_pass_share"]).clip(lower=0.2)
    pm["tackles_int_padj"] = (pm["tackles"] + pm["interceptions"]) * 0.5 / opp
    pm["pressures_padj"] = pm["pressures"] * 0.5 / opp
    pm["aerial_duels"] = pm["aerials_won"] + pm["aerials_lost"]
    return pm


def _mode(series):
    s = series.dropna()
    return s.mode().iat[0] if len(s) else None


def totals(pm, players):
    """One row per player with summed counts, minutes and main position by minutes."""
    pm = add_derived(pm)
    sums = [
        c
        for c in pm.columns
        if c in COUNT_COLUMNS
        or c
        in ("xt_added", "xt_pass", "xt_carry", "tackles_int_padj", "pressures_padj", "aerial_duels")
    ]
    out = pm.groupby("player_id")[["minutes", *sums]].sum()
    out["matches"] = pm[pm["minutes"] > 0].groupby("player_id")["match_id"].nunique()
    for col in ("position", "role", "family"):
        ranked = (
            pm.dropna(subset=[col])
            .groupby(["player_id", col])["minutes"]
            .sum()
            .reset_index()
            .sort_values("minutes")
        )
        out[col] = ranked.groupby("player_id")[col].last()
    info = players.set_index("player_id")[["player", "full_name", "team"]]
    return info.join(out, how="inner").reset_index()


def per90_table(tot):
    """Per-90 and rate metrics. Undefined values stay missing instead of becoming zero."""
    cols = [
        "player_id",
        "player",
        "full_name",
        "team",
        "position",
        "role",
        "family",
        "matches",
        "minutes",
    ]
    out = tot[cols].copy()
    nineties = tot["minutes"] / 90.0
    for name, (_, _, num) in PER90.items():
        out[name] = np.where(nineties > 0, tot[num] / nineties.replace(0, np.nan), np.nan)
    for name, (_, _, num, den, minimum) in RATES.items():
        ok = tot[den] >= minimum
        scale = 100.0 if name.endswith("_pct") else 1.0
        out[name] = (tot[num] / tot[den].where(ok)) * scale
    out["finishing_delta"] = tot["np_goals"] - tot["npxg"]
    return out


def percentiles(per90, min_minutes):
    """Percentile of each metric among eligible players of the same family."""
    eligible = per90[
        (per90["minutes"] >= min_minutes) & per90["family"].notna() & (per90["family"] != "GK")
    ]
    cols = [*PER90, *RATES]
    ranks = eligible.groupby("family")[cols].rank(pct=True) * 100
    for c in LOWER_IS_BETTER:
        ranks[c] = 100 - ranks[c]
    return pd.concat([eligible[["player_id", "family"]], ranks], axis=1)


def shrink(pm, per90, min_minutes):
    """Empirical Bayes shrinkage of per-90 metrics towards the family mean.

    k = within-player variance / between-player variance, expressed in matches of 90 minutes.
    shrunk = (n * observed + k * family mean) / (n + k), n = minutes / 90.
    A metric with no detectable between-player variance is pulled fully to the mean.
    Returns (shrunk table, k table).
    """
    pm = add_derived(pm)
    pm = pm[pm["minutes"] > 0]
    shrunk = per90.copy()
    ks = []
    for fam, group in per90.groupby("family"):
        if fam == "GK":
            continue
        pool = group[group["minutes"] >= min_minutes]
        rows = pm[pm["player_id"].isin(pool["player_id"])]
        n_i = pool.set_index("player_id")["minutes"] / 90.0
        for name, (_, _, num) in PER90.items():
            n_m = rows["minutes"] / 90.0
            rate = rows[num] / n_m
            mean_i = rows.groupby("player_id")[num].sum() / n_i
            resid = n_m * (rate - rows["player_id"].map(mean_i)) ** 2
            dof = len(rows) - rows["player_id"].nunique()
            sigma2 = resid.sum() / dof if dof > 0 else np.nan
            mu = np.average(mean_i, weights=n_i.loc[mean_i.index])
            tau2 = np.average((mean_i - mu) ** 2, weights=n_i.loc[mean_i.index]) - np.mean(
                sigma2 / n_i
            )
            k = sigma2 / tau2 if tau2 > 1e-12 else np.inf
            ks.append({"family": fam, "metric": name, "k_matches": k})
            n = group["minutes"] / 90.0
            value = mu if np.isinf(k) else (n * group[name] + k * mu) / (n + k)
            shrunk.loc[group.index, name] = value
    return shrunk, pd.DataFrame(ks)


def split_half_reliability(pm, min_half_minutes=135):
    """Correlation of each metric between a player's odd and even appearances."""
    pm = add_derived(pm)
    pm = pm[pm["minutes"] > 0].sort_values(["player_id", "match_id"])
    pm["half"] = pm.groupby("player_id").cumcount() % 2
    agg = pm.groupby(["player_id", "half"]).sum(numeric_only=True)
    agg = agg[agg["minutes"] >= min_half_minutes]
    both = agg.groupby(level=0).size()
    ids = both[both == 2].index
    a, b = agg.xs(0, level=1).loc[ids], agg.xs(1, level=1).loc[ids]
    out = []
    for name, (_, _, num) in PER90.items():
        x, y = a[num] / a["minutes"] * 90, b[num] / b["minutes"] * 90
        out.append(
            {
                "metric": name,
                "label": LABELS[name],
                "players": len(ids),
                "split_half_r": float(np.corrcoef(x, y)[0, 1]),
            }
        )
    return pd.DataFrame(out).sort_values("split_half_r", ascending=False)
