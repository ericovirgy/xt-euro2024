# Expected Threat (xT) on UEFA Euro 2024

Which players moved their team closer to a good shot, and how sure can we be?
A small, reproducible analysis on the free StatsBomb open data (51 matches, 1,261 open-play shots,
93,598 open-play passes and carries).

![xT grid](output/xt_grid.png)

## Method

1. **Ingest** (`xt/ingest.py`): StatsBomb event JSON into SQLite (`matches`, `moves`, `shots`, `appearances`).
   Moves are open-play passes and carries. Corners, free kicks, goal kicks, kick-offs and throw-ins are excluded,
   as are penalty and free-kick shots. Minutes played come from Starting XI, substitutions and red cards.
2. **Model** (`xt/model.py`): a 16 x 12 grid of zones. Following Singh (2018),
   `xT(z) = s(z)·g(z) + m(z)·Σ T(z→z')·xT(z')`, solved by value iteration. `s` is the share of actions in the zone
   that are shots, `m = 1 - s`, `T` the transition probabilities over all moves (a failed pass leaves the
   probability mass nowhere, so it lowers the value of the zone), and `g` the mean StatsBomb xG of shots from the zone
   (a deliberate change from goals per shot, which is too noisy with 1,261 shots).
3. **Player value** (`xt/players.py`): xT added by a completed pass or carry = xT(end zone) - xT(start zone),
   summed per player and divided by minutes played, per 90.
4. **Uncertainty**: 200 bootstrap resamples of whole matches. The grid is refitted in every resample, so the
   interval reflects both the player's sample and the grid's. Reported as a 90% interval.
5. **Context**: players with at least 270 minutes, ranked and given a percentile inside their position group
   (GK / DEF / MID / FWD, from the most frequent event position).

## Results

Top of the table (full list in `output/player_xt_per90.csv`):

| Player | Team | Pos | Min | xT/90 | 90% interval |
|---|---|---|---|---|---|
| Jeremy Doku | Belgium | FWD | 324 | 0.372 | 0.163 to 0.863 |
| Lamine Yamal | Spain | FWD | 516 | 0.365 | 0.221 to 0.464 |
| Cody Gakpo | Netherlands | FWD | 550 | 0.272 | 0.146 to 0.441 |
| Ousmane Dembélé | France | FWD | 369 | 0.254 | 0.170 to 0.336 |
| Rafael Leão | Portugal | FWD | 287 | 0.236 | 0.127 to 0.371 |
| Florian Wirtz | Germany | FWD | 292 | 0.205 | 0.138 to 0.275 |
| Joshua Kimmich | Germany | DEF | 506 | 0.200 | 0.088 to 0.315 |
| Toni Kroos | Germany | MID | 492 | 0.194 | 0.090 to 0.323 |

![Top players](output/top_players.png)

**Read the intervals, not just the ranks.** Doku leads on the point estimate, but his interval (four matches)
overlaps with most of the top 15. With 3 to 7 matches per player, only large gaps are informative.

## Checks

- `pytest` runs 8 tests: zone mapping, a closed-form two-zone solution, failed passes lowering value,
  bootstrap weights equal to duplicating rows, minutes with substitutions and red cards, dead-ball filtering.
- `python -m xt.validate output/euro2024.sqlite`: team xT added per match against team open-play xG per match,
  Pearson r = 0.687 over 102 team-matches. The highest grid values are in the zones next to goal (maximum 0.235, central zone on the goal line).

## Limits

- One tournament, one model. The grid is fitted on the same matches it scores (in-sample), and tournament teams
  are not a club league: opposition quality and match state are not modelled.
- xT credits ball progression only. It ignores defending, pressing, off-ball movement and receiving, and it
  tends to favour attackers who receive and carry in advanced zones. It is one input to a recruitment discussion, not a ranking of quality.
- No tracking or physical data, no age or contract information.

## Run it

```
pip install -r requirements.txt
# data: https://github.com/statsbomb/open-data  (competition 55, season 282: matches + events)
python -m xt.report --data data --out output --boot 200
pytest
sqlite3 output/euro2024.sqlite < sql/passing_progression_by_team.sql
```

Data: StatsBomb open data, used under their terms (attribution to StatsBomb required).
