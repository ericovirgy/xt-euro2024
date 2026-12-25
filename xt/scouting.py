"""Read the analysis database and write one-page player reports."""

import argparse
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from . import similarity
from .config import DB_NAME, DEFAULT_OUT
from .metrics import CATEGORY, LABELS, PER90, RATES
from .positions import FAMILY_LABEL

TABLES = (
    "player_metrics",
    "player_percentiles",
    "player_shrunk",
    "intervals",
    "rank_stability",
    "cluster_players",
    "cluster_profiles",
    "cluster_scores",
    "cv_results",
    "knockout_prediction",
    "similarity_eval",
    "reliability",
    "shrinkage_k",
    "xt_grid",
    "team_summary",
    "matches",
    "moves",
    "meta",
    "player_match_xt",
)

LIMITS = (
    "One tournament (UEFA Euro 2024), 3 to 7 matches per player: estimates are noisy.",
    "Event data only: no tracking, physical, age, contract or market information.",
    "Opposition strength and match state are not adjusted for.",
    "xT rewards moving the ball forward; it ignores off-ball movement and defending.",
    "Statistical similarity is a reason to watch a player, not proof that he fits a role.",
)


class NotBuiltError(FileNotFoundError):
    """The analysis database has not been generated yet."""


def load(db_path=DEFAULT_OUT / DB_NAME):
    db_path = Path(db_path)
    if not db_path.exists():
        raise NotBuiltError(
            f"{db_path} not found. Run: python -m xt.download && python -m xt.report"
        )
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        return {t: pd.read_sql(f"SELECT * FROM {t}", con) for t in TABLES}
    finally:
        con.close()


def eligible_pool(data):
    """Shrunk metrics of players that meet the minutes threshold (outfield only)."""
    ids = data["player_percentiles"]["player_id"]
    return data["player_shrunk"][data["player_shrunk"]["player_id"].isin(ids)]


def similar(data, player_id, n=8):
    metric = data["meta"].set_index("key").at["similarity_metric", "value"]
    return similarity.similar_players(eligible_pool(data), player_id, n=n, metric=metric)


def interval(data, player_id, metric, level=90):
    rows = data["intervals"]
    hit = rows[(rows["player_id"] == player_id) & (rows["metric"] == metric)]
    if hit.empty:
        return None
    return float(hit[f"ci{level}_low"].iat[0]), float(hit[f"ci{level}_high"].iat[0])


def _fmt(value, metric):
    if pd.isna(value):
        return "n/a"
    return f"{value:.1f}" if metric.endswith("_pct") else f"{value:.2f}"


def metric_table(data, player_id):
    """Observed, shrunk estimate, 90% interval and position percentile for every metric."""
    observed = data["player_metrics"].set_index("player_id").loc[player_id]
    shrunk = data["player_shrunk"].set_index("player_id").loc[player_id]
    pct = data["player_percentiles"].set_index("player_id")
    rows = []
    for m in [*PER90, *RATES]:
        ci = interval(data, player_id, m)
        rows.append(
            {
                "Category": CATEGORY[m],
                "Metric": LABELS[m],
                "Observed": observed[m],
                "Shrunk estimate": shrunk[m] if m in PER90 else np.nan,
                "90% low": ci[0] if ci else np.nan,
                "90% high": ci[1] if ci else np.nan,
                "Percentile (position)": pct.at[player_id, m] if player_id in pct.index else np.nan,
            }
        )
    return pd.DataFrame(rows)


def build_report(data, player_id, n_similar=5):
    """Markdown recruitment note for one player."""
    p = data["player_metrics"].set_index("player_id").loc[player_id]
    table = metric_table(data, player_id)
    lines = [
        f"# {p['player']} ({p['team']})",
        "",
        f"Role: {p['role'] or 'unknown'} | Minutes: {p['minutes']:.0f} | "
        f"Matches: {p['matches']:.0f} | Data: StatsBomb open data, UEFA Euro 2024",
        "",
    ]
    eligible = player_id in set(data["player_percentiles"]["player_id"])
    if not eligible:
        lines += ["**Sample too small or goalkeeper: no percentiles, similarity or cluster.**", ""]
    else:
        lines += [
            f"Compared with: {FAMILY_LABEL[p['family']].lower()} with at least 270 minutes.",
            "",
        ]
        ranked = table.dropna(subset=["Percentile (position)"]).sort_values(
            "Percentile (position)", ascending=False
        )
        for title, part in (
            ("Strongest relative indicators", ranked.head(5)),
            ("Weakest relative indicators", ranked.tail(4)),
        ):
            lines += [
                f"## {title}",
                "",
                "| Metric | Observed | 90% interval | Percentile |",
                "|---|---|---|---|",
            ]
            for _, r in part.iterrows():
                key = next(k for k, v in LABELS.items() if v == r["Metric"])
                ci = (
                    "n/a"
                    if pd.isna(r["90% low"])
                    else f"{_fmt(r['90% low'], key)} to {_fmt(r['90% high'], key)}"
                )
                lines.append(
                    f"| {r['Metric']} | {_fmt(r['Observed'], key)} | {ci} | "
                    f"{r['Percentile (position)']:.0f} |"
                )
            lines.append("")
    xt_ci = interval(data, player_id, "xt_added")
    ranks = data["rank_stability"]
    hit = ranks[(ranks["player_id"] == player_id) & (ranks["min_minutes"] == 270)]
    if len(hit) and xt_ci:
        r = hit.iloc[0]
        lines += [
            "## Uncertainty",
            "",
            f"xT added per 90: {p['xt_added']:.3f} (90% interval {xt_ci[0]:.3f} to "
            f"{xt_ci[1]:.3f}). Rank among outfield players: median {r['rank_median']:.0f}, "
            f"90% of resamples between {r['rank_p05']:.0f} and {r['rank_p95']:.0f}. "
            f"Share of resamples in the top 10: {100 * r['p_top10']:.0f}%.",
            "",
        ]
    if eligible:
        lines += [
            "## Statistically similar players (to be scouted)",
            "",
            "| Player | Team | Minutes | Distance | Close on | Differs on |",
            "|---|---|---|---|---|---|",
        ]
        for _, s in similar(data, player_id, n=n_similar).iterrows():
            lines.append(
                f"| {s['player']} | {s['team']} | {s['minutes']:.0f} | "
                f"{s['distance']:.2f} | {s['closest_on']} | {s['differs_on']} |"
            )
        lines.append("")
    lines += ["## Limits", ""] + [f"- {text}" for text in LIMITS]
    lines += ["", "Data provided by StatsBomb.", ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="Write a player report to Markdown")
    ap.add_argument("name", help="player name or part of it")
    ap.add_argument("--db", default=DEFAULT_OUT / DB_NAME, type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    data = load(a.db)
    players = data["player_metrics"]
    hit = players[players["player"].str.contains(a.name, case=False, regex=False)]
    if len(hit) != 1:
        ap.error(f"{len(hit)} players match {a.name!r}: {', '.join(hit['player'].head(8))}")
    text = build_report(data, int(hit["player_id"].iat[0]))
    if a.out:
        a.out.write_text(text)
    else:
        print(text)


if __name__ == "__main__":
    main()
