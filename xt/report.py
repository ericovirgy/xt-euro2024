"""Command line entry point: build DB, fit xT, write tables and figures."""
import argparse
import sqlite3
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .ingest import build_database
from .pitch import NX, NY
from .players import run


def plot_grid(xt, path):
    fig, ax = plt.subplots(figsize=(8, 5.4))
    im = ax.imshow(xt.reshape(NY, NX), extent=[0, 120, 80, 0], cmap="viridis", aspect="equal")
    ax.set_title("Expected threat by zone (attacking left to right)")
    ax.set_xlabel("x (StatsBomb pitch units)")
    ax.set_ylabel("y")
    fig.colorbar(im, ax=ax, label="xT")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_top(df, path, n=15):
    top = df.head(n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    y = np.arange(len(top))
    ax.errorbar(top["xt_per90"], y,
                xerr=[top["xt_per90"] - top["ci_low"], top["ci_high"] - top["xt_per90"]],
                fmt="o", capsize=3)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r.player} ({r.team})" for r in top.itertuples()], fontsize=8)
    ax.set_xlabel("xT added per 90 (point estimate, 90% bootstrap interval)")
    ax.set_title("Top players by xT added per 90, min. 270 minutes")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="output")
    ap.add_argument("--boot", type=int, default=200)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    db = out / "euro2024.sqlite"
    build_database(a.data, db)
    con = sqlite3.connect(db)
    xt, df = run(con, n_boot=a.boot)
    np.savetxt(out / "xt_grid.csv", xt.reshape(NY, NX), delimiter=",", fmt="%.5f")
    df.round(4).to_csv(out / "player_xt_per90.csv", index=False)
    plot_grid(xt, out / "xt_grid.png")
    plot_top(df, out / "top_players.png")
    print(df.head(15).round(3).to_string())


if __name__ == "__main__":
    main()
