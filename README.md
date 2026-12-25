# Football Recruitment Analytics Workbench

Explore players, compare profiles, find statistically similar alternatives and test how much the numbers can
be trusted. Python, SQL and Streamlit on StatsBomb open data (UEFA Euro 2024, 51 matches).

*Versão em português: [README.pt-PT.md](README.pt-PT.md). A portfolio project: not used by any club.*

![Player comparison](docs/screenshots/comparison.png)

| | |
|---|---|
| ![Explorer](docs/screenshots/explorer.png) | ![Similarity](docs/screenshots/similarity.png) |
| ![Expected threat](docs/screenshots/xt.png) | ![Report](docs/screenshots/reports.png) |

## What it does

- **Profiles**: progression, creation, finishing, possession and defending per 90, percentiles within position.
- **Uncertainty**: 1,000 match bootstraps, 90/95% intervals, rank distributions, shrinkage for small samples.
- **Similarity**: nearest players within a position group, with the indicators that explain the match.
- **Role clustering**: K-Means vs Gaussian mixtures, with stability tests and an honest verdict.
- **Expected threat**: own 16x12 grid, pitch maps, pass and carry contribution.
- **Reports**: one-page player note (Markdown) and CSV exports; SQL queries in `sql/`.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate      # fish: source .venv/bin/activate.fish
pip install -r requirements.txt                        # exact tested versions: requirements.lock
python -m xt.download                                  # pinned open data, checked by SHA-256
python -m xt.report                                    # about 1 minute on 4 CPU cores
streamlit run app/streamlit_app.py
```

Report for one player: `python -m xt.scouting "Kimmich" --out kimmich.md`.
Tests: `pytest` (offline, on synthetic matches; one extra test checks real tournament facts when built).

## What the validation says

- Team xT added tracks open-play xG in matches not used to fit the grid (r = 0.68, same-match association).
- As a measure of how dangerous a location is, the grid is **weak**: r = 0.12 out of sample, against 0.09 for
  the x coordinate alone.
- No predictive power is claimed (16 knockout teams, r = 0.25).
- Role clusters are mostly unstable with one tournament.

Details: [methodology](docs/METHODOLOGY.md) · [case study](docs/RECRUITMENT-CASE-STUDY.md) ·
[data model](docs/DATA_MODEL.md).

## Limits

One short tournament, 3 to 7 matches per player, unequal opponents. Event data only: no tracking, physical,
age, contract or market data. Goalkeepers are not profiled. Similarity is a reason to watch a player, not
proof that he fits a role.

## Data and attribution

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/statsbomb/logo-reversed.png">
  <img alt="Hudl StatsBomb" src="assets/statsbomb/logo-default.png" width="240">
</picture>

Data provided by [StatsBomb](https://github.com/statsbomb/open-data), used under their open data terms. Raw
data is not redistributed here. The results in this repository are my own analysis, not StatsBomb's opinions.
Use of the data is governed by the StatsBomb Public Data User Agreement, which also asks publications to carry
the StatsBomb logo.
