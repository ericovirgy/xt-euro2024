"""A small synthetic competition so the whole pipeline can be tested offline.

The numbers are random and exist only inside tests; no result shown to users comes from here.
"""

import json
import random

import pytest

POSITIONS = [
    "Goalkeeper",
    "Right Back",
    "Right Center Back",
    "Left Center Back",
    "Left Back",
    "Center Defensive Midfield",
    "Right Center Midfield",
    "Left Center Midfield",
    "Right Wing",
    "Center Forward",
    "Left Wing",
]


def _stamp(sec):
    return f"00:{int(sec // 60):02d}:{sec % 60:06.3f}"


def _match(mid, home, away, rng, squads):
    events, idx = [], 0

    def add(kind, team, sec, period, player=None, position=None, possession=1, **extra):
        nonlocal idx
        idx += 1
        e = {
            "id": f"{mid}-{idx}",
            "type": {"name": kind},
            "team": {"name": team},
            "timestamp": _stamp(sec),
            "period": period,
            "possession": possession,
            "minute": int(sec // 60) + 45 * (period - 1),
            **extra,
        }
        if player:
            e["player"] = {"id": player[0], "name": player[1]}
            e["position"] = {"name": position}
        events.append(e)

    for team in (home, away):
        add(
            "Starting XI",
            team,
            0,
            1,
            tactics={
                "lineup": [
                    {"player": {"id": pid, "name": name}, "position": {"name": pos}}
                    for (pid, name), pos in zip(squads[team], POSITIONS, strict=True)
                ]
            },
        )
    possession = 1
    for period in (1, 2):
        for n in range(700):
            sec = n * 45 * 60 / 700
            if n % 6 == 0:
                possession += 1
                team = rng.choice([home, away])
            i = rng.randrange(11)
            who, pos = squads[team][i], POSITIONS[i]
            x, y = rng.uniform(1, 119), rng.uniform(1, 79)
            end = [min(119.0, max(1.0, x + rng.uniform(-15, 30))), rng.uniform(1, 79)]
            roll = rng.random()
            common = dict(player=who, position=pos, possession=possession, location=[x, y])
            if roll < 0.45:
                extra = {"end_location": end}
                if rng.random() < 0.2:
                    extra["outcome"] = {"name": "Incomplete"}
                add("Pass", team, sec, period, **{"pass": extra}, **common)
            elif roll < 0.70:
                add("Carry", team, sec, period, carry={"end_location": end}, **common)
            elif roll < 0.76:
                add(
                    "Shot",
                    team,
                    sec,
                    period,
                    shot={
                        "type": {"name": "Open Play"},
                        "statsbomb_xg": rng.random() * 0.3,
                        "outcome": {"name": rng.choice(["Goal", "Saved", "Off T", "Saved"])},
                    },
                    **common,
                )
            elif roll < 0.84:
                add("Pressure", team, sec, period, **common)
            elif roll < 0.90:
                add(
                    "Duel",
                    team,
                    sec,
                    period,
                    duel={"type": {"name": "Tackle"}, "outcome": {"name": "Won"}},
                    **common,
                )
            elif roll < 0.95:
                add("Ball Recovery", team, sec, period, **common)
            else:
                add(
                    "Dribble",
                    team,
                    sec,
                    period,
                    dribble={"outcome": {"name": "Complete"}},
                    **common,
                )
        add("Half End", home, 45 * 60, period)
    return events


def make_competition(root, n_matches=12, seed=1):
    rng = random.Random(seed)
    teams = ["Aland", "Borduria", "Cascadia", "Dunedin"]
    squads = {
        t: [(100 * (k + 1) + i, f"{t} Player {i}") for i in range(11)] for k, t in enumerate(teams)
    }
    (root / "events").mkdir(parents=True)
    matches = []
    for m in range(n_matches):
        home, away = teams[m % 4], teams[(m + 1 + m // 4) % 4]
        if home == away:
            away = teams[(m + 2) % 4]
        mid = 9000 + m
        matches.append(
            {
                "match_id": mid,
                "match_date": "2024-01-01",
                "home_team": {"home_team_name": home},
                "away_team": {"away_team_name": away},
                "home_score": 1,
                "away_score": 0,
                "competition_stage": {"name": "Group Stage" if m < 8 else "Final"},
            }
        )
        (root / "events" / f"{mid}.json").write_text(
            json.dumps(_match(mid, home, away, rng, squads))
        )
    (root / "matches.json").write_text(json.dumps(matches))
    return root


@pytest.fixture(scope="session")
def synthetic_data(tmp_path_factory):
    return make_competition(tmp_path_factory.mktemp("synthetic") / "data")


@pytest.fixture(scope="session")
def synthetic_db(synthetic_data, tmp_path_factory):
    from xt.report import run

    return run(synthetic_data, tmp_path_factory.mktemp("out"), n_boot=30, n_boot_cluster=5)
