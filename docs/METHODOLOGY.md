# Methodology

Data: StatsBomb open data, UEFA Euro 2024 (competition 55, season 282), pinned to commit
`4b73468fc5b0f1950f9f66fada70ad3a4f9327cb`. `data_manifest.json` holds a SHA-256 per file.
51 matches, 187,924 events, no duplicate event ids.

## Ingestion rules

- **Playing time** comes from event timestamps per period, so stoppage time and extra time count.
  The penalty shootout does not. Substitutions and red cards end a player's interval.
- **Moves** are open-play passes and carries. Corners, free kicks, goal kicks, kick-offs and throw-ins
  are excluded. Passes with outcome `Unknown` or `Injury Clearance` are excluded, not counted as failures.
- **Positions**: the most frequent position in events. `Substitute` and unrecognised names stay unknown.
- **Comparison groups**: CB, full and wing backs, central midfielders, attacking midfielders and wingers,
  forwards. Goalkeepers are not profiled (no goalkeeper model).
- **Progressive** pass or carry: the distance to the goal centre falls by at least 25% and at least 5 units.
- **Box entry**: a completed pass or carry from outside to inside x >= 102, 18 <= y <= 62.
- **Possession adjustment** (tackles + interceptions, pressures): value x 0.5 / opponent pass share in
  that match. It is a simple proxy, not a measure of time without the ball.

## Expected threat

16 x 12 grid, Singh (2018): `xT(z) = s(z) g(z) + m(z) Σ T(z→z') xT(z')`, value iteration.
`g` is the mean StatsBomb xG of open-play shots from the zone instead of goals per shot (1,261 shots are
too few for goal rates). Failed passes stay in the denominator of `T`, so they lower a zone's value.
A completed move adds `xT(end) - xT(start)`; failed moves add 0 (turnover cost is not modelled).

## Uncertainty

- 1,000 bootstrap resamples of whole matches. The grid is refitted in every resample.
- 90% and 95% percentile intervals for every per-90 indicator.
- For xT per 90: median rank, 5th and 95th percentile of rank, share of resamples in the top 10,
  for thresholds of 180, 270, 360 and 450 minutes.
- Overlapping intervals do **not** show that two players are equal, and no significance test is claimed.
- Resampling matches ignores that a player's matches share opponents and game plans.

## Shrinkage

Per indicator and position group: `shrunk = (n·observed + k·group mean) / (n + k)`, with `n` = 90s played
and `k` = within-player variance / between-player variance (method of moments). When no between-player
variance is detectable, `k` is infinite and everyone gets the group mean. This happens, for example, to
xT added among full backs: in this sample it does not separate them beyond match-to-match noise.
Shrunk values are estimates of past level, **not forecasts**.

## Validation

5-fold cross-validation by match. No test match is used to fit the grid or the baseline that scores it.

| Test (out of fold, pooled) | Pearson | Spearman |
|---|---|---|
| State value: xT grid vs later xG in the same possession (93,382 moves) | 0.118 | 0.175 |
| State value: x-coordinate only (baseline) | 0.092 | 0.159 |
| Team-match: xT added vs open-play xG (102 team-matches) | 0.679 | 0.713 |
| Team-match: final third entries (baseline) | 0.536 | 0.498 |
| Team-match: completed moves (baseline) | 0.386 | 0.383 |

Per-fold and training results are in `output/v2/exports/cv_results.csv`.

What each result means:

- **Mathematical validation**: unit tests (closed-form grid, weights equal to duplicated rows).
- **State value**: a genuine out-of-sample test, and a **weak signal** (skill over a constant about 1%).
  The grid is only slightly better than knowing how far up the pitch the ball is.
- **Team-match**: statistical **association** within the same match, not prediction.
  The 0.687 reported in version 1 was in-sample and is not independent validation.
- **Predictive**: group-stage averages against knockout open-play xG (16 teams): xT added r = 0.25,
  final third entries r = 0.39. Sixteen points support **no predictive claim**.

## Reliability of indicators

Split-half correlation (odd vs even appearances, 140 players): pressures 0.86, dribbles 0.86, passes 0.83,
progressive carries 0.79, box entries 0.75, ... xT added 0.42, xT added by passes 0.29, non-penalty goals
0.15. Volume and style indicators are far more repeatable than value and outcome indicators.

## Similarity

18 shrunk indicators, z-scored within the position group; root mean squared difference.
Chosen over cosine by split-half self-retrieval (124 players): a player's even-match profile ranks, in the
median, in the closest 12.5% to his own odd-match profile (cosine 13.3%, random 50%).
Shrunk values are used for the search; the check uses raw values, and both halves come from one tournament.

## Role clustering

K-Means and diagonal Gaussian mixtures, k = 2 to 5, per position group. Stability is the mean adjusted Rand
index over 100 bootstrap refits. A solution needs at least 5 players per cluster, ARI >= 0.6 to be called
stable and silhouette >= 0.25 to be called separated (working thresholds, not standards).

| Group | Selected | Silhouette | ARI | Verdict |
|---|---|---|---|---|
| Central midfielders (36) | K-Means, 2 | 0.27 | 0.69 | stable and separated, only just |
| Full backs (35) | K-Means, 2 | 0.32 | 0.56 | unstable |
| Centre backs (48) | K-Means, 2 | 0.19 | 0.48 | unstable |
| Attacking mid and wingers (34) | K-Means, 2 | 0.16 | 0.46 | unstable |
| Forwards (17) | K-Means, 2 | 0.47 | 0.79 | not usable (cluster of 2) |

**Conclusion: this tournament does not support a robust role taxonomy.** The clusters mostly separate
"more" from "less" attacking volume.

## Ranking stability across minute thresholds

Share of the 270-minute top 10 (xT per 90) also in the top 10 at 180, 360 and 450 minutes: 6, 5 and 4 of 10.
Thresholds change who looks good.

## Not available

Age, contracts, wages, market value, tracking, physical data, longitudinal seasons. A future integration
would add tables keyed on `player_id` (and a mapping table per provider) next to `player_match`.
