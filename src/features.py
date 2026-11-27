"""Feature construction for shot tables (labelled and stream).

Three families, so ablations can switch each off:
  absolute  : the 24 machine readings as logged (what the guidebook uses)
  context   : pause before the shot, position in the session
  deviation : robust within-session deviation of each reading from the running
              median of the previous shots (|x - med| / MAD), plus summaries
  physics   : recipe-invariant ratios from moulding knowledge
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .raw import FEATURES

KEY = [  # readings that move when a shot deviates from the running process
    "Filling_Time", "Injection_Time", "Max_Injection_Speed", "Max_Back_Pressure",
    "Average_Back_Pressure", "Cushion_Position", "Max_Switch_Over_Pressure",
    "Max_Injection_Pressure", "Plasticizing_Time", "Cycle_Time", "Clamp_Close_Time",
    "Plasticizing_Position",
]
WINDOW = 20
MIN_PERIODS = 3
Z_CLIP = 50.0


def robust_deviation(shots: pd.DataFrame, cols: list[str] = KEY, window: int = WINDOW) -> pd.DataFrame:
    """(x - rolling median of previous shots) / max(rolling MAD, resolution), within a session.

    The first five shots of a session get 0: the median needs three earlier shots and the MAD
    three earlier deviations from it. Flooring a MAD that does not exist yet would divide
    shots 3 and 4 by the logger resolution and flag every session start.
    """
    f = shots[cols]
    g = shots["session"]

    def rmed(x):
        return x.rolling(window, min_periods=MIN_PERIODS).median()

    med = f.groupby(g).transform(lambda x: rmed(x).shift(1))
    mad = f.groupby(g).transform(lambda x: (x - rmed(x)).abs().rolling(window, min_periods=MIN_PERIODS).median().shift(1))
    # A MAD below the logger's resolution is noise, not precision: floor it at
    # one quantisation step of the reading (smallest positive difference seen).
    floor = resolution(f)
    scale = mad.clip(lower=floor, axis=1)  # NaN until the window has a MAD, so z stays 0
    z = ((f - med) / scale).fillna(0.0)
    return z.clip(-Z_CLIP, Z_CLIP)


def resolution(f: pd.DataFrame) -> pd.Series:
    """Quantisation step of each column: the smallest positive gap between
    sorted distinct values (0.01 s for times, 0.1 MPa/degC for pressures and
    temperatures in this logger)."""
    out = {}
    for c in f.columns:
        v = np.sort(f[c].dropna().unique())
        d = np.diff(v)
        d = d[d > 1e-9]
        out[c] = float(d.min()) if len(d) else 1e-6
    return pd.Series(out)


def context_features(shots: pd.DataFrame) -> pd.DataFrame:
    gap = shots["gap_s"].replace(np.inf, 1e6).clip(upper=1e6)
    return pd.DataFrame({
        "log_gap": np.log1p(gap),
        "shot_in_session": shots["shot_in_session"].clip(upper=100),
    }, index=shots.index)


def physics_features(shots: pd.DataFrame) -> pd.DataFrame:
    s = shots
    return pd.DataFrame({
        "fill_ratio": s["Filling_Time"] / s["Injection_Time"],
        "switchover_ratio": s["Max_Switch_Over_Pressure"] / s["Max_Injection_Pressure"],
        "backpressure_ratio": s["Max_Back_Pressure"] / s["Average_Back_Pressure"],
        "shot_stroke": s["Plasticizing_Position"] - s["Cushion_Position"],
        "barrel_gradient": s["Barrel_Temperature_1"] - s["Barrel_Temperature_6"],
    }, index=shots.index)


def deviation_features(shots: pd.DataFrame) -> pd.DataFrame:
    z = robust_deviation(shots)
    out = z.add_prefix("z_")
    out["z_abs_max"] = z.abs().max(axis=1)
    out["z_abs_mean"] = z.abs().mean(axis=1)
    return out


EWMA_ALPHA = 0.3
TREND_WINDOW = 10


def multiscale_features(shots: pd.DataFrame) -> pd.DataFrame:
    """Slower views of the same deviations: an EWMA (about 5 shots of memory)
    and a 10-shot trailing mean, per reading, plus their |.| summaries. A
    defect that builds up over several shots shows here before it shows in
    the instant deviation."""
    z = robust_deviation(shots)
    g = shots["session"]
    ew = z.groupby(g).transform(lambda x: x.ewm(alpha=EWMA_ALPHA).mean())
    tr = z.groupby(g).transform(lambda x: x.rolling(TREND_WINDOW, min_periods=1).mean())
    out = pd.concat([ew.add_prefix("ew_"), tr.add_prefix("tr_")], axis=1)
    out["ew_abs_max"] = ew.abs().max(axis=1)
    out["ew_abs_mean"] = ew.abs().mean(axis=1)
    out["tr_abs_max"] = tr.abs().max(axis=1)
    out["tr_abs_mean"] = tr.abs().mean(axis=1)
    return out


FAMILIES = {
    "absolute": lambda s: s[FEATURES].copy(),
    "context": context_features,
    "deviation": deviation_features,
    "physics": physics_features,
    "multiscale": multiscale_features,
}


def build(shots: pd.DataFrame, families=("absolute", "context", "deviation", "physics", "multiscale")) -> pd.DataFrame:
    parts = [FAMILIES[f](shots) for f in families]
    return pd.concat(parts, axis=1)
