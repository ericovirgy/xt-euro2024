"""Facts about the real tournament; skipped when the analysis has not been built."""

import sqlite3

import pytest

from xt.config import DB_NAME, DEFAULT_OUT

DB = DEFAULT_OUT / DB_NAME
pytestmark = pytest.mark.skipif(not DB.exists(), reason="run python -m xt.report first")


def test_known_tournament_facts():
    con = sqlite3.connect(DB)
    one = lambda sql: con.execute(sql).fetchone()[0]  # noqa: E731
    assert one("SELECT COUNT(*) FROM matches") == 51
    assert one("SELECT SUM(home_score + away_score) FROM matches") == 117
    assert (
        one(
            "SELECT SUM(assists) FROM player_match JOIN players USING(player_id) "
            "WHERE player = 'Lamine Yamal'"
        )
        == 4
    )
    # no team can field more than eleven players' worth of minutes
    assert (
        one(
            "SELECT MAX(t) FROM (SELECT SUM(p.minutes) / m.minutes AS t FROM player_match p "
            "JOIN matches m USING(match_id) GROUP BY p.match_id, p.team)"
        )
        <= 11.0001
    )
    con.close()
