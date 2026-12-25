import numpy as np

from xt.ingest import parse_appearances, parse_moves_and_shots, position_group
from xt.model import fit_grid
from xt.pitch import NX, NY, NZONES, zone_index


def test_zone_index_corners_and_clipping():
    assert zone_index(0, 0) == 0
    assert zone_index(120, 80) == NZONES - 1  # upper bound is clipped into the last zone
    assert zone_index(119.9, 0) == NX - 1
    assert zone_index(0, 79.9) == (NY - 1) * NX


def test_xt_zero_without_shots():
    ms = np.array([0, 1]); me = np.array([1, 2]); ok = np.array([1, 1])
    xt = fit_grid(ms, me, ok, np.array([], dtype=int), np.array([]))
    assert np.all(xt == 0)


def test_xt_two_zone_closed_form():
    # Zone 0: 1 shot (xG 0) is impossible to be useful; build: zone 1 has 1 shot xG 0.5 and
    # 1 successful move to itself -> s=0.5, g=0.5, m=0.5, T11=1 -> xt1 = 0.25 + 0.5*xt1 -> 0.5
    ms = np.array([1]); me = np.array([1]); ok = np.array([1])
    xt = fit_grid(ms, me, ok, np.array([1]), np.array([0.5]))
    assert abs(xt[1] - 0.5) < 1e-6


def test_failed_passes_lower_value():
    sz, xg = np.array([1]), np.array([0.5])
    good = fit_grid(np.array([1, 1]), np.array([1, 1]), np.array([1, 1]), sz, xg)
    bad = fit_grid(np.array([1, 1]), np.array([1, 1]), np.array([1, 0]), sz, xg)
    assert bad[1] < good[1]


def test_bootstrap_weights_equal_duplication():
    rng = np.random.default_rng(0)
    ms = rng.integers(0, NZONES, 200); me = rng.integers(0, NZONES, 200); ok = rng.integers(0, 2, 200)
    sz = rng.integers(0, NZONES, 20); xg = rng.random(20) * 0.3
    w = np.ones(200); w[:50] = 2
    a = fit_grid(ms, me, ok, sz, xg, weights_move=w)
    b = fit_grid(np.r_[ms, ms[:50]], np.r_[me, me[:50]], np.r_[ok, ok[:50]], sz, xg)
    assert np.allclose(a, b)


def _ev(t, minute, team="A", pid=1, **kw):
    e = {"type": {"name": t}, "minute": minute, "team": {"name": team},
         "player": {"id": pid, "name": f"P{pid}"}}
    e.update(kw)
    return e


def test_minutes_substitution_and_red_card():
    events = [
        _ev("Starting XI", 0, tactics={"lineup": [{"player": {"id": 1, "name": "P1"}},
                                                    {"player": {"id": 2, "name": "P2"}}]}),
        _ev("Substitution", 60, pid=1, substitution={"replacement": {"id": 3, "name": "P3"}}),
        _ev("Foul Committed", 80, pid=2, foul_committed={"card": {"name": "Red Card"}}),
    ]
    mins = {r[0]: r[4] for r in parse_appearances(events, 95.0)}
    assert mins == {1: 60.0, 2: 80.0, 3: 35.0}


def test_dead_ball_passes_and_penalties_excluded():
    events = [
        _ev("Pass", 1, location=[10, 10], **{"pass": {"end_location": [20, 20], "type": {"name": "Corner"}}}),
        _ev("Pass", 1, location=[10, 10], **{"pass": {"end_location": [20, 20], "outcome": {"name": "Incomplete"}}}),
        _ev("Shot", 2, location=[100, 40], shot={"type": {"name": "Penalty"}, "statsbomb_xg": 0.78,
                                                  "outcome": {"name": "Goal"}}),
        _ev("Shot", 3, location=[100, 40], shot={"type": {"name": "Open Play"}, "statsbomb_xg": 0.1,
                                                  "outcome": {"name": "Saved"}}),
    ]
    moves, shots = parse_moves_and_shots(events, 1)
    assert len(moves) == 1 and moves[0][-1] == 0
    assert len(shots) == 1 and shots[0][6] == 0.1


def test_position_group():
    assert position_group("Left Wing Back") == "DEF"
    assert position_group("Left Wing") == "FWD"
    assert position_group("Center Defensive Midfield") == "MID"
    assert position_group("Goalkeeper") == "GK"
