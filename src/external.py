"""External check of the physics/deviation idea on another plant's data.

airtlab road-lens dataset (Polenta et al. 2022): 1,451 shots, 13 readings,
quality classes 1 (waste) .. 4. We ask the same two questions we ask of our
data: does the absolute reading separate waste from the rest, and does the
within-run robust deviation of the reading? File order is taken as production
order (the authors list five production days but give no day column), which
is stated as an assumption in the report.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .load import ROOT

PATH = ROOT / "data" / "external" / "airtlab" / "dataset" / "data.csv"
COLS = ["melt_T", "mold_T", "fill_time", "plast_time", "cycle_time", "closing_force", "clamp_peak",
        "torque_peak", "torque_mean", "back_pressure_peak", "inj_pressure_peak", "cushion", "shot_volume", "quality"]


def robust_dev(x: pd.Series, win=20):
    med = x.rolling(win, min_periods=3).median().shift(1)
    mad = (x - x.rolling(win, min_periods=3).median()).abs().rolling(win, min_periods=3).median().shift(1)
    step = np.diff(np.sort(x.unique()))
    floor = float(step[step > 1e-9].min()) if (step > 1e-9).any() else 1e-6
    return ((x - med) / mad.fillna(0).clip(lower=floor)).fillna(0)


def run() -> pd.DataFrame:
    d = pd.read_csv(PATH, sep=";")
    d.columns = COLS
    waste = (d["quality"] == 1).astype(int)
    rows = []
    for c in COLS[:-1]:
        a = roc_auc_score(waste, d[c])
        rows.append({"reading": c, "auc_absolute": max(a, 1 - a), "auc_deviation": roc_auc_score(waste, robust_dev(d[c]).abs())})
    t = pd.DataFrame(rows).sort_values("auc_deviation", ascending=False)
    z = pd.concat([robust_dev(d[c]).abs() for c in ["fill_time", "inj_pressure_peak", "cushion", "back_pressure_peak", "plast_time", "cycle_time"]], axis=1)
    t.attrs["z_abs_max_auc"] = float(roc_auc_score(waste, z.max(1)))
    t.attrs["n"] = int(len(d))
    t.attrs["waste"] = int(waste.sum())
    return t


if __name__ == "__main__":
    t = run()
    print(t.round(3).to_string(index=False))
    print(t.attrs)
