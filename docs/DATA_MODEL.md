# Data model (`output/v2/recruitment.sqlite`)

Keys: `match_id`, `player_id` (StatsBomb ids).

| Table | Grain | Main fields |
|---|---|---|
| `matches` | match | date, teams, stage, score, minutes played |
| `players` | player | display name, full name, team |
| `player_match` | player x match | minutes, position, role, family, team pass share, action counts |
| `moves` | open-play pass or carry | match, event index, possession, start, end, completed |
| `shots` | shot | match, possession, location, xG, goal, shot type |
| `player_match_xt` | player x match | xT added (total, pass, carry) |
| `player_totals` / `player_metrics` | player | summed counts / per-90 and rate indicators |
| `player_percentiles` | eligible player | percentile within position group (100 = best) |
| `player_shrunk` / `shrinkage_k` | player / group x metric | shrunk estimates and their k |
| `intervals` | player x metric | 90% and 95% bootstrap bounds |
| `rank_stability` | player x minute threshold | rank distribution, share in top 10 |
| `cv_results`, `cv_team_match`, `knockout_prediction` | test | validation |
| `similarity_eval`, `reliability` | method / metric | checks |
| `cluster_players`, `cluster_scores`, `cluster_profiles` | player / candidate / cluster | clustering |
| `xt_grid`, `team_summary`, `meta` | zone / team / key | grid, team averages, run settings |

Relations: `player_match.match_id → matches`, `player_match.player_id → players`; every player table joins
on `player_id`.

## For Power BI or Tableau

`output/v2/exports/` has `dim_player.csv`, `dim_match.csv`, `fact_player_match.csv` (star schema) and the
result tables. These are **file exports** to import by hand; there is no live connector. The three star-schema files
restate StatsBomb data, so they are generated on your machine and are not committed to the repository.

## Queries

`sql/` holds rankings, per-90 rebuild from match data, position averages, a player profile, clusters and team
analysis. Run one with:

```
python -c "import sqlite3,sys; [print(r) for r in sqlite3.connect('output/v2/recruitment.sqlite').execute(open(sys.argv[1]).read())]" sql/player_rankings.sql
```
