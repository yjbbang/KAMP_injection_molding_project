"""Validation protocols and metrics.

`random` is the split most teams report; it lets a model memorise which day a
shot came from because failures cluster in a few sessions. `day` (leave-one-day-
out) and `session` (leave-one-session-out) never show the model the day it is
scored on. Thresholds for F1 are chosen on the training folds only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold

SEED = 20261008


def folds(protocol: str, shots: pd.DataFrame, y: np.ndarray, n_splits: int = 5, seed: int = SEED):
    if protocol == "random":
        return list(StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(shots, y))
    if protocol == "day":
        groups = shots["ts"].dt.date.astype(str).to_numpy()
    elif protocol == "session":
        groups = shots["session"].to_numpy()
    else:
        raise ValueError(protocol)
    return list(LeaveOneGroupOut().split(shots, y, groups))


def best_threshold(y: np.ndarray, p: np.ndarray) -> float:
    if y.sum() == 0:
        return 0.5
    grid = np.unique(np.quantile(p, np.linspace(0.5, 0.999, 200)))
    f1 = [f1_score(y, p >= t, zero_division=0) for t in grid]
    return float(grid[int(np.argmax(f1))])


def cross_val(model, X: np.ndarray, y: np.ndarray, splits, scorer=None) -> dict:
    """Out-of-fold probabilities plus a threshold chosen inside each training fold.

    `scorer(model_or_None, X)` can replace the fitted model's predict_proba for
    label-free scores; then no fitting happens.
    """
    p = np.full(len(y), np.nan)
    flag = np.zeros(len(y), dtype=int)
    for tr, te in splits:
        if scorer is not None:
            p[te] = scorer(X[te])
            thr = best_threshold(y[tr], scorer(X[tr]))
        else:
            m = clone(model).fit(X[tr], y[tr])
            p[te] = m.predict_proba(X[te])[:, 1]
            thr = best_threshold(y[tr], m.predict_proba(X[tr])[:, 1])
        flag[te] = (p[te] >= thr).astype(int)
    return {"p": p, "flag": flag}


def summarise(y: np.ndarray, p: np.ndarray, flag: np.ndarray, budgets=(0.02, 0.05, 0.10, 0.20)) -> dict:
    out = {
        "auc": float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan"),
        "ap": float(average_precision_score(y, p)),
        "f1": float(f1_score(y, flag, zero_division=0)),
        "tp": int(((flag == 1) & (y == 1)).sum()),
        "fp": int(((flag == 1) & (y == 0)).sum()),
        "fn": int(((flag == 0) & (y == 1)).sum()),
    }
    order = np.argsort(-p)
    for b in budgets:
        k = max(1, int(round(b * len(y))))
        out[f"recall@{int(b*100)}%"] = float(y[order[:k]].sum() / max(1, y.sum()))
    return out
