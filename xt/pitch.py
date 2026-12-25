"""Pitch geometry for StatsBomb coordinates (120 x 80, attacking left to right)."""

import numpy as np

PITCH_X = 120.0
PITCH_Y = 80.0
NX = 16
NY = 12
NZONES = NX * NY


def zone_index(x, y):
    """Map coordinates to a zone index in [0, NZONES). Works on scalars and arrays."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    col = np.clip((x / PITCH_X * NX).astype(int), 0, NX - 1)
    row = np.clip((y / PITCH_Y * NY).astype(int), 0, NY - 1)
    return row * NX + col
