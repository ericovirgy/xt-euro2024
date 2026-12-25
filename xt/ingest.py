"""Load StatsBomb open-data JSON into SQLite.

The database is always built in a temporary file and moved into place only after a
successful commit. An existing database is kept as a timestamped backup, never dropped.
"""

import json
import logging
import math
import os
import shutil
import sqlite3
import tempfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from .config import BOX_X, BOX_Y, FINAL_THIRD_X, PROGRESSIVE_MIN_GAIN, PROGRESSIVE_RATIO
from .positions import detailed_role, family

log = logging.getLogger(__name__)

# Passes that start from a dead ball are excluded from the open-play model and volume counts.
DEAD_BALL_PASS_TYPES = {"Corner", "Free Kick", "Goal Kick", "Kick Off", "Throw-in"}
# Outcomes that say nothing about the passer's execution are left out altogether.
IGNORED_PASS_OUTCOMES = {"Unknown", "Injury Clearance"}
TACKLE_WON = {"Won", "Success In Play", "Success Out"}
PLAY_PERIODS = (1, 2, 3, 4)  # period 5 is the penalty shootout

COUNT_COLUMNS = (
    "passes",
    "passes_completed",
    "prog_passes",
    "carries",
    "prog_carries",
    "final_third_entries",
    "box_entries",
    "passes_into_box",
    "key_passes",
    "assists",
    "xg_assisted",
    "shots",
    "npxg",
    "np_goals",
    "shot_involvements",
    "dribbles",
    "dribbles_completed",
    "dispossessed",
    "miscontrols",
    "fouls_won",
    "tackles",
    "tackles_won",
    "interceptions",
    "pressures",
    "recoveries",
    "clearances",
    "blocks",
    "aerials_won",
    "aerials_lost",
    "dribbled_past",
    "fouls_committed",
)


class DataError(ValueError):
    """Raised when the input files are missing or malformed."""


def seconds(event):
    """Seconds since the start of the event's period."""
    h, m, s = event["timestamp"].split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def period_offsets(events):
    """Elapsed seconds before each period, and the total playing time in seconds."""
    length = defaultdict(float)
    for e in events:
        if e["period"] in PLAY_PERIODS:
            length[e["period"]] = max(length[e["period"]], seconds(e))
    offsets, total = {}, 0.0
    for p in sorted(length):
        offsets[p] = total
        total += length[p]
    return offsets, total


def parse_appearances(events):
    """Minutes and most frequent position per player, from line-ups, substitutions and red cards."""
    offsets, total = period_offsets(events)
    start, end, team, names, positions = {}, {}, {}, {}, defaultdict(Counter)
    for e in events:
        kind = e["type"]["name"]
        if kind == "Starting XI":
            for p in e["tactics"]["lineup"]:
                pid = p["player"]["id"]
                start[pid], team[pid], names[pid] = 0.0, e["team"]["name"], p["player"]["name"]
                if "position" in p:
                    positions[pid][p["position"]["name"]] += 1
            continue
        if e["period"] not in PLAY_PERIODS:
            continue
        now = offsets[e["period"]] + seconds(e)
        if kind == "Substitution":
            off, on = e["player"]["id"], e["substitution"]["replacement"]
            end[off] = min(end.get(off, total), now)
            start[on["id"]], team[on["id"]], names[on["id"]] = now, e["team"]["name"], on["name"]
        elif kind in ("Foul Committed", "Bad Behaviour"):
            card = (e.get("foul_committed") or e.get("bad_behaviour") or {}).get("card")
            if card and card["name"] in ("Red Card", "Second Yellow"):
                pid = e["player"]["id"]
                end[pid] = min(end.get(pid, total), now)
        if "player" in e and "position" in e and e["position"]["name"] != "Substitute":
            positions[e["player"]["id"]][e["position"]["name"]] += 1
    rows = []
    for pid, began in start.items():
        minutes = max(end.get(pid, total) - began, 0.0) / 60.0
        top = positions[pid].most_common(1)[0][0] if positions[pid] else None
        rows.append(
            {
                "player_id": pid,
                "player": names[pid],
                "team": team[pid],
                "position": top,
                "role": detailed_role(top),
                "family": family(top),
                "minutes": minutes,
            }
        )
    return rows


def _goal_distance(x, y):
    return math.hypot(120.0 - x, 40.0 - y)


def is_progressive(x0, y0, x1, y1):
    start, finish = _goal_distance(x0, y0), _goal_distance(x1, y1)
    return finish <= PROGRESSIVE_RATIO * start and start - finish >= PROGRESSIVE_MIN_GAIN


def _in_box(x, y):
    return x >= BOX_X and BOX_Y[0] <= y <= BOX_Y[1]


def parse_events(events, match_id):
    """Return (moves, shots, counts) where counts maps player_id to a Counter of actions."""
    moves, shots = [], []
    counts = defaultdict(Counter)
    shot_xg = {e["id"]: e["shot"]["statsbomb_xg"] for e in events if e["type"]["name"] == "Shot"}
    involved, shot_possessions = defaultdict(set), set()
    for idx, e in enumerate(events):
        if e["period"] not in PLAY_PERIODS or "player" not in e:
            continue
        kind, pid, team = e["type"]["name"], e["player"]["id"], e["team"]["name"]
        c = counts[pid]
        key = (team, e.get("possession"))
        for aerial_holder in ("pass", "shot", "clearance", "miscontrol"):
            if e.get(aerial_holder, {}).get("aerial_won"):
                c["aerials_won"] += 1
        if kind == "Pass":
            p = e["pass"]
            outcome = p.get("outcome", {}).get("name")
            ptype = p.get("type", {}).get("name")
            if p.get("shot_assist") or p.get("goal_assist"):
                c["key_passes"] += 1
                c["xg_assisted"] += shot_xg.get(p.get("assisted_shot_id"), 0.0)
            if p.get("goal_assist"):
                c["assists"] += 1
            if ptype == "Interception":
                c["interceptions"] += 1
            if ptype in DEAD_BALL_PASS_TYPES or outcome in IGNORED_PASS_OUTCOMES:
                continue
            (x0, y0), (x1, y1) = e["location"][:2], p["end_location"][:2]
            done = outcome is None
            involved[pid].add(key)
            c["passes"] += 1
            c["passes_completed"] += done
            moves.append(
                (
                    match_id,
                    idx,
                    pid,
                    team,
                    e["period"],
                    e.get("possession"),
                    x0,
                    y0,
                    x1,
                    y1,
                    "pass",
                    int(done),
                )
            )
            if done:
                c["prog_passes"] += is_progressive(x0, y0, x1, y1)
                c["final_third_entries"] += x0 < FINAL_THIRD_X <= x1
                entered = _in_box(x1, y1) and not _in_box(x0, y0)
                c["box_entries"] += entered
                c["passes_into_box"] += entered
        elif kind == "Carry":
            (x0, y0), (x1, y1) = e["location"][:2], e["carry"]["end_location"][:2]
            involved[pid].add(key)
            c["carries"] += 1
            c["prog_carries"] += is_progressive(x0, y0, x1, y1)
            c["final_third_entries"] += x0 < FINAL_THIRD_X <= x1
            c["box_entries"] += _in_box(x1, y1) and not _in_box(x0, y0)
            moves.append(
                (
                    match_id,
                    idx,
                    pid,
                    team,
                    e["period"],
                    e.get("possession"),
                    x0,
                    y0,
                    x1,
                    y1,
                    "carry",
                    1,
                )
            )
        elif kind == "Shot":
            s = e["shot"]
            shot_type, goal = s["type"]["name"], s["outcome"]["name"] == "Goal"
            involved[pid].add(key)
            shot_possessions.add(key)
            if shot_type != "Penalty":
                c["shots"] += 1
                c["npxg"] += s["statsbomb_xg"]
                c["np_goals"] += goal
            shots.append(
                (
                    match_id,
                    idx,
                    pid,
                    team,
                    e["period"],
                    e.get("possession"),
                    e["location"][0],
                    e["location"][1],
                    s["statsbomb_xg"],
                    int(goal),
                    shot_type,
                )
            )
        elif kind == "Dribble":
            involved[pid].add(key)
            c["dribbles"] += 1
            c["dribbles_completed"] += e["dribble"]["outcome"]["name"] == "Complete"
        elif kind == "Duel":
            duel = e["duel"]
            if duel["type"]["name"] == "Tackle":
                c["tackles"] += 1
                c["tackles_won"] += duel.get("outcome", {}).get("name") in TACKLE_WON
            elif duel["type"]["name"] == "Aerial Lost":
                c["aerials_lost"] += 1
        elif kind == "Ball Recovery":
            c["recoveries"] += not e.get("ball_recovery", {}).get("recovery_failure", False)
        else:
            simple = {
                "Interception": "interceptions",
                "Pressure": "pressures",
                "Clearance": "clearances",
                "Block": "blocks",
                "Dispossessed": "dispossessed",
                "Miscontrol": "miscontrols",
                "Foul Won": "fouls_won",
                "Dribbled Past": "dribbled_past",
                "Foul Committed": "fouls_committed",
            }
            if kind in simple:
                c[simple[kind]] += 1
    for pid, keys in involved.items():
        counts[pid]["shot_involvements"] = len(keys & shot_possessions)
    return moves, shots, counts


SCHEMA = f"""
CREATE TABLE matches(match_id INTEGER PRIMARY KEY, match_date TEXT, home TEXT, away TEXT,
  stage TEXT, home_score INTEGER, away_score INTEGER, minutes REAL);
CREATE TABLE players(player_id INTEGER PRIMARY KEY, player TEXT, full_name TEXT, team TEXT);
CREATE TABLE moves(match_id INTEGER, idx INTEGER, player_id INTEGER, team TEXT, period INTEGER,
  possession INTEGER, x0 REAL, y0 REAL, x1 REAL, y1 REAL, kind TEXT, completed INTEGER);
CREATE TABLE shots(match_id INTEGER, idx INTEGER, player_id INTEGER, team TEXT, period INTEGER,
  possession INTEGER, x REAL, y REAL, xg REAL, goal INTEGER, shot_type TEXT);
CREATE TABLE player_match(match_id INTEGER, player_id INTEGER, team TEXT, position TEXT,
  role TEXT, family TEXT, minutes REAL, team_pass_share REAL,
  {", ".join(f"{c} REAL" for c in COUNT_COLUMNS)},
  PRIMARY KEY (match_id, player_id));
CREATE INDEX ix_moves_match ON moves(match_id);
CREATE INDEX ix_pm_player ON player_match(player_id);
"""


def _read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise DataError(f"cannot read {path}: {exc}") from exc


def _load(con, data_dir):
    matches = _read_json(data_dir / "matches.json")
    if not matches:
        raise DataError("matches.json is empty")
    players = {}
    for m in matches:
        mid = m["match_id"]
        events = _read_json(data_dir / "events" / f"{mid}.json")
        ids = [e["id"] for e in events if "id" in e]
        if len(ids) != len(set(ids)):
            raise DataError(f"duplicate event ids in match {mid}")
        nick = {}
        lineup_path = data_dir / "lineups" / f"{mid}.json"
        if lineup_path.exists():
            for side in _read_json(lineup_path):
                for p in side["lineup"]:
                    nick[p["player_id"]] = p.get("player_nickname") or p["player_name"]
        con.execute(
            "INSERT INTO matches VALUES (?,?,?,?,?,?,?,?)",
            (
                mid,
                m.get("match_date"),
                m["home_team"]["home_team_name"],
                m["away_team"]["away_team_name"],
                m["competition_stage"]["name"],
                m["home_score"],
                m["away_score"],
                period_offsets(events)[1] / 60.0,
            ),
        )
        moves, shots, counts = parse_events(events, mid)
        con.executemany(f"INSERT INTO moves VALUES ({','.join('?' * 12)})", moves)
        con.executemany(f"INSERT INTO shots VALUES ({','.join('?' * 11)})", shots)
        passes = Counter(
            e["team"]["name"]
            for e in events
            if e["type"]["name"] == "Pass" and e["period"] in PLAY_PERIODS
        )
        total_passes = sum(passes.values()) or 1
        for a in parse_appearances(events):
            pid = a["player_id"]
            players[pid] = (pid, nick.get(pid, a["player"]), a["player"], a["team"])
            row = [
                mid,
                pid,
                a["team"],
                a["position"],
                a["role"],
                a["family"],
                a["minutes"],
                passes[a["team"]] / total_passes,
            ]
            row += [float(counts.get(pid, {}).get(col, 0)) for col in COUNT_COLUMNS]
            con.execute(f"INSERT INTO player_match VALUES ({','.join('?' * len(row))})", row)
    con.executemany("INSERT INTO players VALUES (?,?,?,?)", players.values())


def publish(staging, db_path):
    """Move a finished database into place, keeping any previous one as a backup."""
    db_path = Path(db_path)
    backup = None
    if db_path.exists():
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        backup = db_path.with_name(f"{db_path.name}.{stamp}.bak")
        shutil.copy2(db_path, backup)
        log.info("previous database kept at %s", backup.name)
    os.replace(staging, db_path)
    return backup


def build_database(data_dir, db_path):
    """Build db_path from data_dir. Returns the backup path of a replaced database, or None."""
    data_dir, db_path = Path(data_dir), Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=db_path.parent, suffix=".building")
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        con = sqlite3.connect(tmp)
        try:
            con.executescript(SCHEMA)
            with con:
                _load(con, data_dir)
        finally:
            con.close()
        return publish(tmp, db_path)
    finally:
        tmp.unlink(missing_ok=True)
