"""The questions asked of every outside dataset, on one table shape.

Input: one row per shot (or cycle, part, batch) in production order, with
  `session`  a run of production (lot, day, or a split at long pauses),
  `y`        1 for a failed shot, 0 otherwise,
  the numeric readings named in `readings`, and optionally `cavity`.
Output, as plain numbers:
  * deviation  label-free score: max |z| of the within-session robust deviations (and their
               EWMA), the same computation as for CN7/RG3, as AUC and AP against `y`
  * leakage    a random forest on the absolute readings under a random stratified 5-fold
               and under a session hold-out: the gap is how much of the random-split score
               comes from recognising the session rather than the defect
  * cavity     failed parts per cavity when the data names the cavity
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold

from . import features

SEED = 20261008


def deviation(d: pd.DataFrame, readings: list[str]) -> dict:
    d = d.reset_index(drop=True)
    z = features.robust_deviation(d, readings)
    ew = z.groupby(d["session"]).transform(lambda x: x.ewm(alpha=features.EWMA_ALPHA).mean())
    y = d["y"].to_numpy()
    out = {"rows": int(len(d)), "sessions": int(d["session"].nunique()), "failed": int(y.sum()), "fail_rate": float(y.mean())}
    for name, s in (("instant", z.abs().max(axis=1)), ("ewma", ew.abs().max(axis=1))):
        out[f"{name}_auc"] = float(roc_auc_score(y, s))
        out[f"{name}_ap"] = float(average_precision_score(y, s))
    return out


def leakage(d: pd.DataFrame, readings: list[str], folds: int = 5) -> dict:
    d = d.reset_index(drop=True)
    X = d[readings].to_numpy(float)
    X = np.where(np.isfinite(X), X, np.nanmedian(X, axis=0))
    y = d["y"].to_numpy()
    rf = lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced", n_jobs=1, random_state=SEED)  # noqa: E731
    out = {}
    for name, splits in (("random", StratifiedKFold(folds, shuffle=True, random_state=SEED).split(X, y)),
                         ("session", GroupKFold(min(folds, d["session"].nunique())).split(X, y, d["session"]))):
        p = np.full(len(y), np.nan)
        for tr, te in splits:
            if y[tr].min() == y[tr].max():
                continue
            p[te] = rf().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        ok = ~np.isnan(p)
        out[f"rf_{name}_auc"] = float(roc_auc_score(y[ok], p[ok]))
        out[f"rf_{name}_ap"] = float(average_precision_score(y[ok], p[ok]))
    return out


def cavity(d: pd.DataFrame) -> dict:
    if "cavity" not in d:
        return {}
    t = d.groupby("cavity")["y"].agg(["sum", "size"])
    return {"failed_by_cavity": {str(k): int(v) for k, v in t["sum"].items()}, "parts_by_cavity": {str(k): int(v) for k, v in t["size"].items()}}


def sessions_from_gaps(ts: pd.Series, gap_s: float) -> pd.Series:
    """A new session wherever consecutive records are more than `gap_s` seconds apart."""
    gap = ts.diff().dt.total_seconds()
    return (gap.isna() | (gap > gap_s)).cumsum()
