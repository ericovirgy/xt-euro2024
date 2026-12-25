import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from xt import scouting, similarity
from xt.clustering import judge
from xt.validate import later_possession_xg, match_folds

ROOT = Path(__file__).resolve().parents[1]


def test_folds_are_disjoint_and_cover_all_matches():
    folds = match_folds(np.arange(23), k=5)
    assert sorted(m for f in folds for m in f) == list(range(23))


def test_later_possession_xg_only_looks_forward():
    moves = pd.DataFrame(
        {"match_id": [1, 1, 1], "team": ["A"] * 3, "possession": [1, 1, 2], "idx": [1, 3, 5]}
    )
    shots = pd.DataFrame(
        {"match_id": [1], "team": ["A"], "possession": [1], "idx": [2], "xg": [0.3]}
    )
    assert later_possession_xg(moves, shots).tolist() == [0.3, 0.0, 0.0]


def test_cluster_verdicts():
    good = {"min_size": 9, "stability_ari": 0.8, "silhouette": 0.4}
    assert judge(good) == "stable and separated"
    assert judge({**good, "silhouette": 0.1}) == "stable but overlapping"
    assert judge({**good, "stability_ari": 0.3}).startswith("unstable")
    assert judge({**good, "min_size": 2}).startswith("not usable")


def test_identifiers_are_never_similarity_features():
    assert not {"player", "player_id", "team", "full_name", "minutes"} & set(similarity.FEATURES)


def test_pipeline_end_to_end(synthetic_db):
    data = scouting.load(synthetic_db)
    players = data["player_metrics"]
    assert len(players) == 44 and players["minutes"].max() > 270
    ci = data["intervals"]
    assert (ci["ci95_low"] <= ci["ci90_low"] + 1e-9).all()
    assert (ci["ci90_high"] <= ci["ci95_high"] + 1e-9).all()
    ranks = data["rank_stability"]
    assert ranks["p_top10"].between(0, 1).all()
    assert set(data["cv_results"]["split"]) == {"train", "test", "pooled test"}
    pid = int(data["player_percentiles"]["player_id"].iat[0])
    found = scouting.similar(data, pid)
    family = players.set_index("player_id")["family"]
    assert pid not in set(found["player_id"])
    assert set(family.loc[found["player_id"]]) == {family.loc[pid]}
    assert "Data provided by StatsBomb" in scouting.build_report(data, pid)


def test_sql_queries_run(synthetic_db):
    con = sqlite3.connect(synthetic_db)
    for path in sorted((ROOT / "sql").glob("*.sql")):
        con.execute(path.read_text()).fetchall()
    con.close()


def test_missing_database_is_explained(tmp_path):
    with pytest.raises(scouting.NotBuiltError, match="python -m xt.report"):
        scouting.load(tmp_path / "nothing.sqlite")


def test_every_dashboard_page_renders(synthetic_db, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("XT_DB", str(synthetic_db))
    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=120).run()
    for page in at.sidebar.radio[0].options:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, (page, [e.value for e in at.exception])
