import sqlite3

import pytest

from xt.ingest import DataError, build_database, is_progressive, parse_appearances, parse_events
from xt.positions import detailed_role, family


def _ev(kind, sec, period=1, pid=1, team="A", idx=None, **extra):
    e = {
        "id": idx or f"{kind}-{period}-{sec}-{pid}",
        "type": {"name": kind},
        "period": period,
        "timestamp": f"00:{sec // 60:02d}:{sec % 60:02d}.000",
        "team": {"name": team},
        "player": {"id": pid, "name": f"P{pid}"},
        "possession": 1,
    }
    e.update(extra)
    return e


def _xi(*ids):
    return {
        "id": "xi",
        "type": {"name": "Starting XI"},
        "period": 1,
        "timestamp": "00:00:00.000",
        "team": {"name": "A"},
        "tactics": {"lineup": [{"player": {"id": i, "name": f"P{i}"}} for i in ids]},
    }


def test_minutes_include_stoppage_and_ignore_shootout():
    events = [
        _xi(1, 2),
        _ev("Half End", 48 * 60, 1),
        _ev(
            "Substitution", 15 * 60, 2, pid=1, substitution={"replacement": {"id": 3, "name": "P3"}}
        ),
        _ev("Foul Committed", 30 * 60, 2, pid=2, foul_committed={"card": {"name": "Red Card"}}),
        _ev("Half End", 50 * 60, 2),
        _ev("Shot", 10 * 60, 5, pid=3),  # penalty shootout adds no playing time
    ]
    minutes = {r["player_id"]: r["minutes"] for r in parse_appearances(events)}
    assert minutes == pytest.approx({1: 63.0, 2: 78.0, 3: 35.0})


@pytest.mark.parametrize(
    "name, expected",
    [
        ("Left Wing Back", "FB"),
        ("Right Center Back", "CB"),
        ("Left Wing", "AM/W"),
        ("Center Defensive Midfield", "MID"),
        ("Right Center Forward", "ST"),
        ("Goalkeeper", "GK"),
        ("Substitute", None),
        ("Something New", None),
        (None, None),
    ],
)
def test_unknown_positions_are_not_guessed(name, expected):
    assert family(name) == expected


def test_detailed_roles_are_kept():
    assert detailed_role("Left Center Midfield") == "Central Midfield"
    assert detailed_role("Center Attacking Midfield") == "Attacking Midfield"


def test_pass_filters_penalties_and_assists():
    events = [
        _ev(
            "Pass",
            1,
            idx="a",
            location=[90, 40],
            **{"pass": {"end_location": [110, 40], "shot_assist": True, "assisted_shot_id": "s"}},
        ),
        _ev(
            "Pass",
            2,
            idx="b",
            location=[10, 10],
            **{"pass": {"end_location": [20, 20], "type": {"name": "Corner"}}},
        ),
        _ev(
            "Pass",
            3,
            idx="c",
            location=[10, 10],
            **{"pass": {"end_location": [20, 20], "outcome": {"name": "Unknown"}}},
        ),
        _ev(
            "Pass",
            4,
            idx="d",
            location=[10, 10],
            **{"pass": {"end_location": [20, 20], "outcome": {"name": "Incomplete"}}},
        ),
        _ev(
            "Shot",
            5,
            idx="s",
            location=[110, 40],
            shot={"type": {"name": "Open Play"}, "statsbomb_xg": 0.2, "outcome": {"name": "Goal"}},
        ),
        _ev(
            "Shot",
            6,
            idx="p",
            location=[108, 40],
            shot={"type": {"name": "Penalty"}, "statsbomb_xg": 0.78, "outcome": {"name": "Goal"}},
        ),
    ]
    moves, shots, counts = parse_events(events, 1)
    c = counts[1]
    assert [m[-1] for m in moves] == [1, 0]
    assert len(shots) == 2 and c["shots"] == 1 and c["np_goals"] == 1
    assert c["passes"] == 2 and c["key_passes"] == 1 and c["xg_assisted"] == pytest.approx(0.2)
    assert c["box_entries"] == 1 and c["prog_passes"] == 1 and c["shot_involvements"] == 1


def test_progressive_definition():
    assert is_progressive(60, 40, 90, 40)
    assert not is_progressive(60, 40, 62, 40)
    assert not is_progressive(90, 40, 80, 40)


def test_rebuild_keeps_a_backup(synthetic_data, tmp_path):
    db = tmp_path / "db.sqlite"
    assert build_database(synthetic_data, db) is None
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE user_notes(x)")
    con.commit()
    con.close()
    backup = build_database(synthetic_data, db)
    assert backup.exists()
    old = sqlite3.connect(backup)
    assert old.execute("SELECT name FROM sqlite_master WHERE name='user_notes'").fetchone()
    old.close()


def test_failed_build_leaves_database_untouched(synthetic_data, tmp_path):
    db = tmp_path / "db.sqlite"
    build_database(synthetic_data, db)
    before = db.read_bytes()
    with pytest.raises(DataError):
        build_database(tmp_path / "missing", db)
    assert db.read_bytes() == before
    assert not list(tmp_path.glob("*.building"))
