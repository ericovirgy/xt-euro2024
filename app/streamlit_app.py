"""Football Recruitment Analytics Workbench (UEFA Euro 2024, StatsBomb open data).

Run: streamlit run app/streamlit_app.py
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from xt import scouting  # noqa: E402
from xt.config import DB_NAME, DEFAULT_OUT, MIN_MINUTES, RANK_THRESHOLDS  # noqa: E402
from xt.metrics import CATEGORY, LABELS, PER90, RATES  # noqa: E402
from xt.pitch import NX, NY, zone_index  # noqa: E402
from xt.positions import FAMILY_LABEL  # noqa: E402

RADAR = [
    "xt_added",
    "prog_passes",
    "prog_carries",
    "box_entries",
    "key_passes",
    "npxg",
    "passes",
    "pass_pct",
    "tackles_int_padj",
    "pressures_padj",
    "recoveries",
    "aerials_won",
]

st.set_page_config(
    page_title="Football Recruitment Analytics Workbench", page_icon="⚽", layout="wide"
)


@st.cache_data(show_spinner="Loading analysis")
def load(path, stamp):  # stamp invalidates the cache when the database is rebuilt
    return scouting.load(path)


db = Path(os.environ.get("XT_DB", DEFAULT_OUT / DB_NAME))
try:
    data = load(str(db), db.stat().st_mtime if db.exists() else 0)
except scouting.NotBuiltError as exc:
    st.error(str(exc))
    st.stop()

players = data["player_metrics"]
ELIGIBLE = set(data["player_percentiles"]["player_id"])
PCT = data["player_percentiles"].set_index("player_id")
NAME = {r.player_id: f"{r.player} · {r.team}" for r in players.itertuples()}


def table(frame, **kwargs):
    st.dataframe(frame, hide_index=True, width="stretch", **kwargs)


def chart(fig):
    st.plotly_chart(fig, width="stretch")


def csv_button(frame, name):
    st.download_button(
        "Download CSV", frame.to_csv(index=False), name, "text/csv", key=f"dl-{name}"
    )


def pick_player(label, key, default="Lamine Yamal", eligible_only=True):
    pool = players[players["player_id"].isin(ELIGIBLE)] if eligible_only else players
    ids = pool.sort_values("player")["player_id"].tolist()
    start = next((i for i, p in enumerate(ids) if NAME[p].startswith(default)), 0)
    return st.selectbox(label, ids, index=start, format_func=NAME.get, key=key)


def radar(ids):
    fig = go.Figure()
    labels = [LABELS[m] for m in RADAR]
    for pid in ids:
        values = PCT.loc[pid, RADAR].fillna(0).tolist()
        fig.add_trace(
            go.Scatterpolar(
                r=values + values[:1],
                theta=labels + labels[:1],
                fill="toself",
                name=NAME[pid],
                opacity=0.6,
            )
        )
    fig.update_layout(
        polar={"radialaxis": {"range": [0, 100]}},
        height=520,
        title="Percentile within own position group",
    )
    return fig


def pitch(fig):
    line = {"color": "white", "width": 1.5}
    for x0, y0, x1, y1 in (
        (0, 0, 120, 80),
        (0, 18, 18, 62),
        (102, 18, 120, 62),
        (0, 30, 6, 50),
        (114, 30, 120, 50),
    ):
        fig.add_shape(type="rect", x0=x0, y0=y0, x1=x1, y1=y1, line=line)
    fig.add_shape(type="line", x0=60, y0=0, x1=60, y1=80, line=line)
    fig.add_shape(type="circle", x0=50, y0=30, x1=70, y1=50, line=line)
    fig.update_xaxes(range=[0, 120], visible=False)
    fig.update_yaxes(range=[80, 0], visible=False, scaleanchor="x")
    fig.update_layout(height=560, margin={"l": 0, "r": 0, "t": 40, "b": 0})
    return fig


# ---------------------------------------------------------------- pages
def overview():
    st.subheader("Recruitment overview")
    matches = data["matches"]
    c = st.columns(5)
    c[0].metric("Matches", len(matches))
    c[1].metric("Teams", players["team"].nunique())
    c[2].metric("Players with minutes", int((players["minutes"] > 0).sum()))
    c[3].metric(f"Outfield, {MIN_MINUTES}+ min", len(ELIGIBLE))
    c[4].metric("Goals", int(matches["home_score"].sum() + matches["away_score"].sum()))
    left, right = st.columns(2)
    fam = (
        players["family"]
        .map(FAMILY_LABEL)
        .fillna("Unknown")
        .value_counts()
        .rename_axis("Position group")
        .reset_index(name="Players")
    )
    with left:
        chart(
            px.bar(
                fam,
                x="Players",
                y="Position group",
                orientation="h",
                title="Players by position group",
            )
        )
    with right:
        chart(
            px.histogram(
                players,
                x="minutes",
                nbins=30,
                title="Minutes played per player",
                labels={"minutes": "Minutes"},
            )
        )
    team = data["team_summary"].sort_values("xt_added", ascending=False)
    chart(
        px.scatter(
            team,
            x="xt_added",
            y="open_play_xg",
            text="team",
            height=520,
            labels={"xt_added": "xT added per match", "open_play_xg": "Open-play xG per match"},
            title="Teams: ball progression and chance quality",
        )
    )
    table(
        team.rename(
            columns={
                "team": "Team",
                "matches": "Matches",
                "xt_added": "xT added",
                "prog_passes": "Progressive passes",
                "prog_carries": "Progressive carries",
                "box_entries": "Box entries",
                "open_play_xg": "Open-play xG",
            }
        ).round(2)
    )
    st.caption(
        "Team figures are per match. Teams played between 3 and 7 matches against "
        "different opponents."
    )


def explorer():
    st.subheader("Player explorer")
    c = st.columns(4)
    query = c[0].text_input("Search name")
    fams = c[1].multiselect(
        "Position group", [f for f in FAMILY_LABEL if f != "GK"], format_func=FAMILY_LABEL.get
    )
    teams = c[2].multiselect("Team", sorted(players["team"].unique()))
    minimum = c[3].slider("Minimum minutes", 90, 630, MIN_MINUTES, 30)
    metric = st.selectbox("Rank by", [*PER90, *RATES], format_func=LABELS.get)
    view = players[(players["minutes"] >= minimum) & (players["family"] != "GK")]
    if query:
        view = view[
            view["player"].str.contains(query, case=False, regex=False)
            | view["full_name"].str.contains(query, case=False, regex=False)
        ]
    if fams:
        view = view[view["family"].isin(fams)]
    if teams:
        view = view[view["team"].isin(teams)]
    if view.empty:
        st.info("No player matches these filters.")
        return
    view = view.dropna(subset=[metric]).sort_values(metric, ascending=False)
    level = st.radio("Interval", [90, 95], horizontal=True, format_func=lambda v: f"{v}%")
    ci = data["intervals"]
    ci = ci[ci["metric"] == metric].set_index("player_id")
    view = view.assign(
        low=view["player_id"].map(ci[f"ci{level}_low"]),
        high=view["player_id"].map(ci[f"ci{level}_high"]),
    )
    shown = view[["player", "team", "role", "matches", "minutes", metric, "low", "high"]]
    table(
        shown.rename(
            columns={
                "player": "Player",
                "team": "Team",
                "role": "Role",
                "matches": "Matches",
                "minutes": "Minutes",
                metric: LABELS[metric],
                "low": f"{level}% low",
                "high": f"{level}% high",
            }
        ).round(3)
    )
    csv_button(shown, f"explorer_{metric}.csv")
    top = view.head(15).iloc[::-1]
    if top["low"].notna().any():
        fig = go.Figure(
            go.Scatter(
                x=top[metric],
                y=top["player"],
                mode="markers",
                error_x={
                    "type": "data",
                    "symmetric": False,
                    "array": (top["high"] - top[metric]).clip(lower=0),
                    "arrayminus": (top[metric] - top["low"]).clip(lower=0),
                },
            )
        )
        fig.update_layout(height=520, title=f"Top 15: {LABELS[metric]} ({level}% interval)")
        chart(fig)
    if minimum < MIN_MINUTES:
        st.warning("Below 270 minutes the per-90 values are very unstable.")
    if metric == "xt_added":
        st.markdown("**How stable is the ranking?**")
        threshold = st.radio(
            "Minutes threshold for ranking", RANK_THRESHOLDS, index=1, horizontal=True
        )
        ranks = data["rank_stability"]
        ranks = ranks[ranks["min_minutes"] == threshold].merge(
            players[["player_id", "player", "team"]], on="player_id"
        )
        ranks = ranks.sort_values("p_top10", ascending=False).head(15)
        ranks["p_top10"] = (100 * ranks["p_top10"]).round(0)
        table(
            ranks[
                [
                    "player",
                    "team",
                    "matches",
                    "minutes",
                    "rank_median",
                    "rank_p05",
                    "rank_p95",
                    "p_top10",
                ]
            ]
            .rename(
                columns={
                    "player": "Player",
                    "team": "Team",
                    "matches": "Matches",
                    "minutes": "Minutes",
                    "rank_median": "Median rank",
                    "rank_p05": "Rank (5th pct)",
                    "rank_p95": "Rank (95th pct)",
                    "p_top10": "In top 10 (% of resamples)",
                }
            )
            .round(0)
        )


def comparison():
    st.subheader("Player comparison")
    ids = sorted(ELIGIBLE, key=NAME.get)
    default = [p for p in ids if NAME[p].startswith(("Lamine Yamal", "Jérémy Doku"))]
    chosen = st.multiselect(
        "Players (2 to 4)", ids, default=default, format_func=NAME.get, max_selections=4
    )
    if len(chosen) < 2:
        st.info("Select at least two players.")
        return
    rows = players.set_index("player_id").loc[chosen]
    if rows["family"].nunique() > 1:
        st.warning(
            "These players belong to different position groups. Percentiles are relative "
            "to each player's own group."
        )
    cols = st.columns(len(chosen))
    for col, pid in zip(cols, chosen, strict=True):
        r = rows.loc[pid]
        col.metric(
            NAME[pid], f"{r['minutes']:.0f} min", f"{r['matches']:.0f} matches", delta_color="off"
        )
    chart(radar(chosen))
    base = chosen[0]
    out = []
    for m in [*PER90, *RATES]:
        row = {"Category": CATEGORY[m], "Metric": LABELS[m]}
        for pid in chosen:
            row[NAME[pid]] = rows.at[pid, m]
        row["Gap: second minus first"] = rows.at[chosen[1], m] - rows.at[base, m]
        out.append(row)
    out = pd.DataFrame(out).round(3)
    table(out, height=600)
    csv_button(out, "comparison.csv")


def similarity_page():
    st.subheader("Player similarity")
    pid = pick_player("Reference player", "sim-player")
    n = st.slider("How many candidates", 3, 15, 8)
    found = scouting.similar(data, pid, n=n)
    table(
        found.drop(columns="player_id")
        .rename(
            columns={
                "player": "Player",
                "team": "Team",
                "role": "Role",
                "minutes": "Minutes",
                "distance": "Distance",
                "closest_on": "Close on",
                "differs_on": "Differs on",
            }
        )
        .round(2)
    )
    csv_button(found, "similar_players.csv")
    other = st.selectbox("Compare profiles with", found["player_id"], format_func=NAME.get)
    chart(radar([pid, other]))
    check = data["similarity_eval"].sort_values("median_self_rank_pct").iloc[0]
    st.caption(
        "Distance is computed on 18 shrunk indicators, standardised within the position group. "
        "It is not a probability and does not mean two players are interchangeable. "
        f"Check of the method ({check['metric']}): a player's even-match profile ranks, in the "
        f"median, in the closest {100 * check['median_self_rank_pct']:.0f}% to his own "
        f"odd-match profile (random would be 50%, {check['players']:.0f} players)."
    )


def clusters_page():
    st.subheader("Role clustering")
    profiles, scores = data["cluster_profiles"], data["cluster_scores"]
    fam = st.selectbox(
        "Position group",
        sorted(profiles["family"].unique()),
        format_func=FAMILY_LABEL.get,
        index=sorted(profiles["family"].unique()).index("MID"),
    )
    best = scores[(scores["family"] == fam) & (scores["selected"] == 1)].iloc[0]
    message = (
        f"**Verdict: {best['verdict']}.** {best['method']} with {best['k']:.0f} clusters, "
        f"{best['n']:.0f} players. Silhouette {best['silhouette']:.2f}, stability (ARI) "
        f"{best['stability_ari']:.2f}, sizes {best['sizes']}."
    )
    (st.success if best["verdict"] == "stable and separated" else st.warning)(message)
    points = data["cluster_players"]
    points = points[points["family"] == fam].merge(
        players[["player_id", "player", "team"]], on="player_id"
    )
    points["Cluster"] = points["cluster"].astype(str) + ": " + points["cluster_name"]
    chart(
        px.scatter(
            points,
            x="pc1",
            y="pc2",
            color="Cluster",
            hover_name="player",
            hover_data={"team": True, "pc1": False, "pc2": False},
            height=520,
            title=f"PCA view ({100 * points['pc_variance'].iat[0]:.0f}% of variance)",
        )
    )
    table(
        profiles[profiles["family"] == fam][["cluster", "cluster_name", "size", "traits"]].rename(
            columns={
                "cluster": "Cluster",
                "cluster_name": "Data-driven label",
                "size": "Players",
                "traits": "Distinguishing features",
            }
        )
    )
    table(
        points[["player", "team", "Cluster"]]
        .sort_values(["Cluster", "player"])
        .rename(columns={"player": "Player", "team": "Team"})
    )
    with st.expander("All candidates tested (K-Means and Gaussian mixtures)"):
        table(scores[scores["family"] == fam].drop(columns=["family", "verdict"]).round(3))


def xt_page():
    st.subheader("Expected threat")
    grid = data["xt_grid"]
    z = grid.sort_values("zone")["xt"].to_numpy().reshape(NY, NX)
    xs, ys = (np.arange(NX) + 0.5) * 120 / NX, (np.arange(NY) + 0.5) * 80 / NY
    fig = go.Figure(go.Heatmap(x=xs, y=ys, z=z, colorscale="Viridis", colorbar={"title": "xT"}))
    fig.update_layout(title="Value of having the ball in each zone (attacking to the right)")
    chart(pitch(fig))
    pid = pick_player("Player", "xt-player", eligible_only=False)
    kind = st.radio("Actions", ["pass", "carry"], horizontal=True)
    moves = data["moves"]
    mine = moves[(moves["player_id"] == pid) & (moves["completed"] == 1) & (moves["kind"] == kind)]
    value = grid.set_index("zone")["xt"]
    gain = (
        value.loc[zone_index(mine["x1"], mine["y1"])].to_numpy()
        - value.loc[zone_index(mine["x0"], mine["y0"])].to_numpy()
    )
    best = mine.assign(gain=gain).nlargest(20, "gain")
    fig = go.Figure(
        go.Heatmap(
            x=[0, 120],
            y=[0, 80],
            z=[[0, 0], [0, 0]],
            showscale=False,
            colorscale=[[0, "#2e7d4f"], [1, "#2e7d4f"]],
            hoverinfo="skip",
        )
    )
    for r in best.itertuples():
        fig.add_annotation(
            x=r.x1,
            y=r.y1,
            ax=r.x0,
            ay=r.y0,
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            arrowhead=2,
            arrowwidth=2,
            arrowcolor="#ffd54f",
            text="",
        )
    fig.update_layout(title=f"Top 20 {kind} actions by xT added: {NAME[pid]}")
    chart(pitch(fig))
    r = players.set_index("player_id").loc[pid]
    c = st.columns(3)
    c[0].metric("xT added per 90", f"{r['xt_added']:.3f}")
    c[1].metric("From passes per 90", f"{r['xt_pass']:.3f}")
    c[2].metric("From carries per 90", f"{r['xt_carry']:.3f}")
    with st.expander("Validation (out of sample)", expanded=False):
        cv = data["cv_results"]
        pooled = cv[cv["split"] == "pooled test"]
        table(pooled.drop(columns=["fold", "split"]).round(4))
        st.markdown("Group stage to knockout stage, 16 teams:")
        table(data["knockout_prediction"].round(3))
        st.caption(
            "The state-value signal is weak for every model, and 16 teams cannot support "
            "a claim of predictive power. Team-match correlations are association within "
            "the same match."
        )


def reports():
    st.subheader("Recruitment reports")
    pid = pick_player("Player", "report-player", eligible_only=False)
    report = scouting.build_report(data, pid)
    c = st.columns(2)
    c[0].download_button("Download report (Markdown)", report, f"report_{pid}.md", "text/markdown")
    metrics_table = scouting.metric_table(data, pid)
    c[1].download_button(
        "Download all indicators (CSV)",
        metrics_table.to_csv(index=False),
        f"indicators_{pid}.csv",
        "text/csv",
    )
    st.markdown(report)
    with st.expander("All indicators: observed, shrunk estimate, interval, percentile"):
        table(metrics_table.round(3), height=600)
        st.caption(
            "Shrunk estimate: observed value pulled towards the position average in "
            "proportion to the noise of that indicator. It is not a forecast."
        )


PAGES = {
    "Recruitment overview": overview,
    "Player explorer": explorer,
    "Player comparison": comparison,
    "Player similarity": similarity_page,
    "Role clustering": clusters_page,
    "Expected threat": xt_page,
    "Recruitment reports": reports,
}

st.title("Football Recruitment Analytics Workbench")
st.caption("UEFA Euro 2024 · StatsBomb open data · a portfolio project, not club data")
choice = st.sidebar.radio("Area", list(PAGES))
st.sidebar.caption(
    "Data provided by StatsBomb. 51 matches; 3 to 7 per player. "
    "Use the numbers to decide whom to watch, not whom to sign."
)
LOGO = Path(__file__).resolve().parents[1] / "assets" / "statsbomb" / "logo-default.png"
st.sidebar.image(str(LOGO), width=200)
PAGES[choice]()
