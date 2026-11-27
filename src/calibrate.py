"""Probability calibration and uncertainty for very few positives.

Venn-ABERS (Vovk et al.) gives, for each test score, a pair (p0, p1) from two
isotonic fits that include the test point labelled 0 and labelled 1. Their
spread is an honest width for the calibrated probability; with 20 positives
it stays wide where the data is thin. `bootstrap_ci` gives interval estimates
for ranking metrics, which is how the report states every headline number.
"""
from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, roc_auc_score


def venn_abers(cal_scores, cal_y, test_scores):
    """(p, p0, p1) for each test score; equal scores share one pair of isotonic fits."""
    cal_scores, cal_y, test_scores = map(np.asarray, (cal_scores, cal_y, test_scores))
    uniq, inv = np.unique(test_scores, return_inverse=True)
    p0, p1 = np.empty(len(uniq)), np.empty(len(uniq))
    for i, s in enumerate(uniq):
        for lab, out in ((0, p0), (1, p1)):
            iso = IsotonicRegression(out_of_bounds="clip").fit(np.r_[cal_scores, s], np.r_[cal_y, lab])
            out[i] = iso.predict([s])[0]
    p0, p1 = p0[inv], p1[inv]
    p = p1 / (1 - p0 + p1)
    return p, p0, p1


def reliability(y, p, bins=(0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0)):
    y, p = np.asarray(y), np.asarray(p)
    idx = np.digitize(p, bins[1:-1])
    rows = []
    for b in range(len(bins) - 1):
        m = idx == b
        if m.sum():
            rows.append({"bin": f"[{bins[b]:.2f},{bins[b+1]:.2f})", "n": int(m.sum()), "mean_pred": float(p[m].mean()), "observed": float(y[m].mean())})
    return rows


def bootstrap_ci(y, p, metric="auc", n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    vals = []
    for _ in range(n_boot):
        i = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]  # stratified
        vals.append(roc_auc_score(y[i], p[i]) if metric == "auc" else average_precision_score(y[i], p[i]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
