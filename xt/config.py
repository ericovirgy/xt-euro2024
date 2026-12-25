"""Central configuration. Every threshold used by the pipeline and the app lives here."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data"
DEFAULT_OUT = ROOT / "output" / "v2"
DB_NAME = "recruitment.sqlite"

# StatsBomb open data, pinned to one commit so results are reproducible.
OPEN_DATA_COMMIT = "4b73468fc5b0f1950f9f66fada70ad3a4f9327cb"
COMPETITION_ID = 55  # UEFA Euro
SEASON_ID = 282  # 2024

MIN_MINUTES = 270  # eligibility for rankings, percentiles, similarity and clusters
RANK_THRESHOLDS = (180, 270, 360, 450)
N_BOOT = 1000
SEED = 7
CV_FOLDS = 5

# Geometry in StatsBomb units (120 x 80, every team attacks left to right)
FINAL_THIRD_X = 80.0
BOX_X = 102.0
BOX_Y = (18.0, 62.0)
PROGRESSIVE_RATIO = 0.75  # end distance to goal at most 75% of start distance
PROGRESSIVE_MIN_GAIN = 5.0
