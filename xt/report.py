"""Run the whole pipeline: ingest, xT, profiles, uncertainty, validation, clusters, exports."""

import argparse
import logging
import sqlite3
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import clustering, metrics, similarity, uncertainty, validate
from .config import (
    DB_NAME,
    DEFAULT_DATA,
    DEFAULT_OUT,
    MIN_MINUTES,
    N_BOOT,
    OPEN_DATA_COMMIT,
    SEED,
)
from .ingest import build_database, publish
from .model import fit_grid, move_gain, open_play_shots, zones_from_frame
from .pitch import NX, NY

log = logging.getLogger(__name__)


def add_xt(moves, shots, pm):
    """Fit the grid on all matches and attach xT added (total, pass, carry) to player_match."""
    open_shots = open_play_shots(shots)
    ms, me, sz = zones_from_frame(moves, open_shots)
    ok = moves["completed"].to_numpy()
    grid = fit_grid(ms, me, ok, sz, open_shots["xg"].to_numpy())
    moves = moves.assign(xt_gain=move_gain(ok, ms, me, grid))
    by_kind = (
        moves.groupby(["match_id", "player_id", "kind"])["xt_gain"]
        .sum()
        .unstack(fill_value=0.0)
        .rename(columns={"pass": "xt_pass", "carry": "xt_carry"})
    )
    pm = pm.merge(by_kind, on=["match_id", "player_id"], how="left")
    pm[["xt_pass", "xt_carry"]] = pm[["xt_pass", "xt_carry"]].fillna(0.0)
    pm["xt_added"] = pm["xt_pass"] + pm["xt_carry"]
    return grid, moves, pm


def team_summary(pm, shots, matches):
    open_shots = open_play_shots(shots)
    team = pm.groupby(["team", "match_id"])[
        ["xt_added", "prog_passes", "prog_carries", "box_entries"]
    ].sum()
    xg = open_shots.groupby(["team", "match_id"])["xg"].sum()
    team = team.join(xg).fillna({"xg": 0.0}).groupby("team").mean()
    team.insert(0, "matches", pm.groupby("team")["match_id"].nunique())
    return team.rename(columns={"xg": "open_play_xg"}).reset_index()


def analyse(con, n_boot, n_boot_cluster):
    """Compute every analysis table and write it to the (new) database."""
    read = lambda name: pd.read_sql(f"SELECT * FROM {name}", con)  # noqa: E731
    moves, shots, pm = read("moves"), read("shots"), read("player_match")
    players, matches = read("players"), read("matches")

    grid, moves, pm = add_xt(moves, shots, pm)
    tot = metrics.totals(pm, players)
    per90 = metrics.per90_table(tot)
    pct = metrics.percentiles(per90, MIN_MINUTES)
    log.info("profiles: %d players, %d eligible", len(per90), len(pct))
    shrunk, k_table = metrics.shrink(pm, per90, MIN_MINUTES)
    reliability = metrics.split_half_reliability(pm)

    log.info("bootstrap: %d resamples", n_boot)
    intervals, ranks = uncertainty.bootstrap(moves, shots, pm, n_boot, SEED, MIN_MINUTES)

    log.info("cross-validation")
    cv, cv_team = validate.cross_validate(moves, shots)
    knockout = validate.knockout_prediction(moves, shots, matches)

    pool = shrunk[shrunk["player_id"].isin(pct["player_id"])]
    sim_eval = similarity.evaluate_metrics(pm, pool)
    best_metric = sim_eval.sort_values("median_self_rank_pct")["metric"].iat[0]
    log.info("clustering")
    clusters, scores, profiles = clustering.cluster_players(pool, n_boot=n_boot_cluster)

    grid_table = pd.DataFrame(
        {
            "zone": np.arange(NX * NY),
            "col": np.arange(NX * NY) % NX,
            "row": np.arange(NX * NY) // NX,
            "xt": grid,
        }
    )
    meta = pd.DataFrame(
        {
            "key": ["open_data_commit", "n_boot", "min_minutes", "seed", "similarity_metric"],
            "value": [OPEN_DATA_COMMIT, n_boot, MIN_MINUTES, SEED, best_metric],
        }
    )
    tables = {
        "player_totals": tot,
        "player_metrics": per90,
        "player_percentiles": pct,
        "player_shrunk": shrunk,
        "shrinkage_k": k_table,
        "reliability": reliability,
        "intervals": intervals,
        "rank_stability": ranks,
        "cv_results": cv,
        "cv_team_match": cv_team,
        "knockout_prediction": knockout,
        "similarity_eval": sim_eval,
        "cluster_players": clusters,
        "cluster_scores": scores,
        "cluster_profiles": profiles,
        "xt_grid": grid_table,
        "team_summary": team_summary(pm, shots, matches),
        "meta": meta,
        "player_match_xt": pm[["match_id", "player_id", "xt_added", "xt_pass", "xt_carry"]],
    }
    with con:
        for name, table in tables.items():
            table.to_sql(name, con, index=False, if_exists="fail")
    return tables


def export(tables, con, out):
    """CSV exports, including a small star schema for Power BI or Tableau import."""
    folder = out / "exports"
    folder.mkdir(exist_ok=True)
    wanted = [
        "player_metrics",
        "player_percentiles",
        "player_shrunk",
        "intervals",
        "rank_stability",
        "cv_results",
        "knockout_prediction",
        "similarity_eval",
        "reliability",
        "cluster_players",
        "cluster_scores",
        "cluster_profiles",
        "team_summary",
        "xt_grid",
    ]
    for name in wanted:
        tables[name].round(4).to_csv(folder / f"{name}.csv", index=False)
    pd.read_sql("SELECT * FROM players", con).to_csv(folder / "dim_player.csv", index=False)
    pd.read_sql("SELECT * FROM matches", con).to_csv(folder / "dim_match.csv", index=False)
    pd.read_sql(
        """SELECT pm.*, x.xt_added, x.xt_pass, x.xt_carry FROM player_match pm
                   JOIN player_match_xt x USING (match_id, player_id)""",
        con,
    ).round(4).to_csv(folder / "fact_player_match.csv", index=False)


def plot_grid(grid, path):
    fig, ax = plt.subplots(figsize=(8, 5.4))
    im = ax.imshow(grid.reshape(NY, NX), extent=[0, 120, 80, 0], cmap="viridis", aspect="equal")
    ax.set_title("Expected threat by zone (attacking left to right)")
    ax.set_xlabel("x (StatsBomb pitch units)")
    ax.set_ylabel("y")
    fig.colorbar(im, ax=ax, label="xT")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def run(data_dir, out, n_boot=N_BOOT, n_boot_cluster=100):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    db = out / DB_NAME
    # Everything is built in a private staging folder; the live database changes only at the end.
    with tempfile.TemporaryDirectory(dir=out) as staging_dir:
        staging = Path(staging_dir) / DB_NAME
        build_database(data_dir, staging)
        con = sqlite3.connect(staging)
        try:
            tables = analyse(con, n_boot, n_boot_cluster)
            export(tables, con, out)
        finally:
            con.close()
        plot_grid(tables["xt_grid"]["xt"].to_numpy(), out / "xt_grid.png")
        publish(staging, db)
    log.info("written to %s", out)
    return db


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=DEFAULT_DATA, type=Path)
    ap.add_argument("--out", default=DEFAULT_OUT, type=Path)
    ap.add_argument("--boot", type=int, default=N_BOOT)
    ap.add_argument("--cluster-boot", type=int, default=100)
    a = ap.parse_args()
    if a.boot < 1:
        ap.error("--boot must be positive")
    if not (a.data / "matches.json").exists():
        ap.error(f"no data in {a.data}; run: python -m xt.download")
    run(a.data, a.out, a.boot, a.cluster_boot)


if __name__ == "__main__":
    main()
