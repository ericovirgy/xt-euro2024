"""Load StatsBomb open-data JSON into a SQLite database.

Tables
  matches(match_id, home, away, stage, home_score, away_score, minutes)
  moves(match_id, player_id, player, team, x0, y0, x1, y1, kind, completed)
  shots(match_id, player_id, player, team, x, y, xg, goal)
  appearances(match_id, player_id, player, team, position, minutes)
"""
import json
import sqlite3
from collections import Counter
from pathlib import Path

# Passes that start from a dead ball are excluded from the open-play model.
DEAD_BALL_PASS_TYPES = {"Corner", "Free Kick", "Goal Kick", "Kick Off", "Throw-in"}

SCHEMA = """
DROP TABLE IF EXISTS matches; DROP TABLE IF EXISTS moves;
DROP TABLE IF EXISTS shots; DROP TABLE IF EXISTS appearances;
CREATE TABLE matches(match_id INTEGER PRIMARY KEY, home TEXT, away TEXT, stage TEXT,
  home_score INTEGER, away_score INTEGER, minutes REAL);
CREATE TABLE moves(match_id INTEGER, player_id INTEGER, player TEXT, team TEXT,
  x0 REAL, y0 REAL, x1 REAL, y1 REAL, kind TEXT, completed INTEGER);
CREATE TABLE shots(match_id INTEGER, player_id INTEGER, player TEXT, team TEXT,
  x REAL, y REAL, xg REAL, goal INTEGER);
CREATE TABLE appearances(match_id INTEGER, player_id INTEGER, player TEXT, team TEXT,
  position TEXT, minutes REAL);
CREATE INDEX ix_moves_match ON moves(match_id);
"""


def position_group(name):
    """Collapse a StatsBomb position name into GK / DEF / MID / FWD."""
    if name is None:
        return None
    if "Goalkeeper" in name:
        return "GK"
    if "Back" in name:
        return "DEF"
    if "Midfield" in name:
        return "MID"
    return "FWD"


def _end_minute(events):
    """Last minute of the match, including extra time."""
    return float(max(e.get("minute", 0) for e in events)) + 1.0


def parse_appearances(events, match_end):
    """Minutes played per player from Starting XI, substitutions and red cards."""
    start, end, team_of, name_of = {}, {}, {}, {}
    pos_counter = {}
    for e in events:
        t = e["type"]["name"]
        if t == "Starting XI":
            for p in e["tactics"]["lineup"]:
                pid = p["player"]["id"]
                start[pid] = 0.0
                team_of[pid] = e["team"]["name"]
                name_of[pid] = p["player"]["name"]
        elif t == "Substitution":
            off = e["player"]["id"]
            on = e["substitution"]["replacement"]
            end[off] = min(end.get(off, match_end), float(e["minute"]))
            start[on["id"]] = float(e["minute"])
            team_of[on["id"]] = e["team"]["name"]
            name_of[on["id"]] = on["name"]
        elif t in ("Foul Committed", "Bad Behaviour"):
            card = (e.get("foul_committed") or e.get("bad_behaviour") or {}).get("card")
            if card and card["name"] in ("Red Card", "Second Yellow"):
                pid = e["player"]["id"]
                end[pid] = min(end.get(pid, match_end), float(e["minute"]))
        if "player" in e and "position" in e:
            pos_counter.setdefault(e["player"]["id"], Counter())[e["position"]["name"]] += 1
    rows = []
    for pid, s in start.items():
        minutes = max(end.get(pid, match_end) - s, 0.0)
        pos = pos_counter.get(pid)
        top = pos.most_common(1)[0][0] if pos else None
        rows.append((pid, name_of[pid], team_of[pid], position_group(top), minutes))
    return rows


def parse_moves_and_shots(events, match_id):
    moves, shots = [], []
    for e in events:
        t = e["type"]["name"]
        if t == "Pass":
            p = e["pass"]
            if p.get("type", {}).get("name") in DEAD_BALL_PASS_TYPES:
                continue
            (x0, y0), (x1, y1) = e["location"][:2], p["end_location"][:2]
            moves.append((match_id, e["player"]["id"], e["player"]["name"], e["team"]["name"],
                          x0, y0, x1, y1, "pass", 0 if "outcome" in p else 1))
        elif t == "Carry":
            (x0, y0), (x1, y1) = e["location"][:2], e["carry"]["end_location"][:2]
            moves.append((match_id, e["player"]["id"], e["player"]["name"], e["team"]["name"],
                          x0, y0, x1, y1, "carry", 1))
        elif t == "Shot":
            s = e["shot"]
            if s["type"]["name"] in ("Penalty", "Free Kick"):
                continue
            shots.append((match_id, e["player"]["id"], e["player"]["name"], e["team"]["name"],
                          e["location"][0], e["location"][1], s["statsbomb_xg"],
                          1 if s["outcome"]["name"] == "Goal" else 0))
    return moves, shots


def build_database(data_dir, db_path):
    data_dir = Path(data_dir)
    matches = json.loads((data_dir / "matches.json").read_text())
    con = sqlite3.connect(db_path)
    con.executescript(SCHEMA)
    for m in matches:
        mid = m["match_id"]
        events = json.loads((data_dir / "events" / f"{mid}.json").read_text())
        end = _end_minute(events)
        con.execute("INSERT INTO matches VALUES (?,?,?,?,?,?,?)",
                    (mid, m["home_team"]["home_team_name"], m["away_team"]["away_team_name"],
                     m["competition_stage"]["name"], m["home_score"], m["away_score"], end))
        moves, shots = parse_moves_and_shots(events, mid)
        con.executemany("INSERT INTO moves VALUES (?,?,?,?,?,?,?,?,?,?)", moves)
        con.executemany("INSERT INTO shots VALUES (?,?,?,?,?,?,?,?)", shots)
        con.executemany("INSERT INTO appearances VALUES (?,?,?,?,?,?)",
                        [(mid, pid, n, t, pos, mins) for pid, n, t, pos, mins in parse_appearances(events, end)])
    con.commit()
    con.close()
