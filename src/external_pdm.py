"""Label-free transfer check on the KAMP 「사출성형 예지보전 AI 데이터셋」.

Another plant, another machine (1,030,635 shots, 2021-01..05), no labels. The
same session/EWMA-deviation code runs on its readings that correspond to ours;
the question is only whether the score behaves the same way: near zero in
steady production, spikes at lot starts (restart transients) and at isolated
events, with a share above the CN7-trained alarm threshold that a plant could
inspect. Lots are given by the dataset's No_Shot counter resetting to 0.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import features
from .load import ROOT

PATH = ROOT / "data" / "external" / "kamp_raw" / "pdm" / "InjectionMolding_Raw_Data.csv"
READINGS = ["Cycle_Time", "Injection_Peak_Press", "VP_Press", "Minimum_Cushion", "Plasticizing_Time",
            "Max_Injection_Rate", "Screw_Velocity", "VP_Position", "Weighing_Start_Position", "Plasticizing_End_Position"]


def load(nrows=None) -> pd.DataFrame:
    d = pd.read_csv(PATH, nrows=nrows, usecols=["No_Shot"] + READINGS)
    d["session"] = (d["No_Shot"].diff().fillna(1) < 0).cumsum()  # counter reset -> new lot
    d["shot_in_session"] = d["No_Shot"]
    d["gap_s"] = d["Cycle_Time"]
    return d


def run(threshold: float, nrows=None) -> dict:
    d = load(nrows)
    z = features.robust_deviation(d, READINGS)
    d["ew_abs_max"] = z.abs().max(axis=1)  # instant score, the same one the alarm uses
    hot = d["ew_abs_max"] >= threshold
    pos = d["shot_in_session"]
    lots = d.groupby("session").size()
    out = {
        "shots": int(len(d)), "lots": int(d["session"].nunique()), "median_lot_size": float(lots.median()),
        "threshold": threshold,
        "share_above_threshold": float(hot.mean()),
        "share_above_first10_of_lot": float(hot[pos < 10].mean()),
        "share_above_after_first10": float(hot[pos >= 10].mean()),
        "lots_with_alarm_in_first10": float(d[pos < 10].groupby("session")["ew_abs_max"].max().ge(threshold).mean()),
        "score_quantiles": {q: float(np.quantile(d["ew_abs_max"], q)) for q in (0.5, 0.9, 0.99, 0.999)},
    }
    d[["session", "shot_in_session", "ew_abs_max"]].to_csv(ROOT / "outputs" / "tables" / "external_pdm_scores.csv.gz", index=False, compression="gzip", lineterminator="\n")
    return out


if __name__ == "__main__":
    thr = json.load(open(ROOT / "outputs" / "results.json", encoding="utf-8"))["cn7"]["alarm"]["threshold"]
    print(json.dumps(run(thr), indent=1))
