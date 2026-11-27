"""Load the competition CSVs and collapse them to the shot level.

The four competition files are z-standardised per file. Every labelled row
occurs twice (one row per moulded part of a two-part shot); the process
variables are per shot, the PassOrFail label is per part. `to_shots` groups
identical feature rows into one shot and keeps how many of its parts failed.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PRODUCTS = ("cn7", "rg3")
IDX = "Unnamed: 0"
LABEL = "PassOrFail"


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in (IDX, LABEL)]


def load_labeled(product: str) -> pd.DataFrame:
    df = pd.read_csv(RAW / f"moldset_labeled_{product}.csv")
    return df.rename(columns={IDX: "row_id"})


def load_unlabeled(product: str) -> pd.DataFrame:
    df = pd.read_csv(RAW / f"moldset_unlabeled_{product}.csv")
    return df.rename(columns={IDX: "row_id"})


def to_shots(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse duplicate feature rows into shots, in first-appearance order.

    Returns one row per shot with: shot_id, first_row_id, n_parts, and when the
    input is labelled, n_fail (parts that failed) and y (1 if any part failed).
    """
    feats = [c for c in df.columns if c not in ("row_id", LABEL)]
    agg = {"first_row_id": ("row_id", "min"), "n_parts": ("row_id", "size")}
    if LABEL in df.columns:
        agg["n_fail"] = (LABEL, "sum")
    shots = df.groupby(feats, as_index=False, sort=False).agg(**agg)
    shots = shots.sort_values("first_row_id").reset_index(drop=True)
    shots.insert(0, "shot_id", np.arange(len(shots)))
    if LABEL in df.columns:
        shots["y"] = (shots["n_fail"] > 0).astype(int)
    return shots
