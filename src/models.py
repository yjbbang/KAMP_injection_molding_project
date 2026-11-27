"""Model zoo used in the comparison table.

Every entry is (feature families, estimator or label-free scorer). Baselines
reproduce the guidebook's setting (absolute readings, random split); the
deviation models are what this work proposes.
"""
from __future__ import annotations

import numpy as np
import lightgbm as lgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .cv import SEED

ABS = ("absolute",)
DEV = ("context", "deviation", "physics")
MS = ("context", "deviation", "physics", "multiscale")
ALL = ("absolute", "context", "deviation", "physics")
ALLMS = ("absolute", "context", "deviation", "physics", "multiscale")


def lr(C=0.05):
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, class_weight="balanced", C=C))


def rf(depth=None):
    return RandomForestClassifier(500, max_depth=depth, class_weight="balanced_subsample",
                                  min_samples_leaf=3, random_state=SEED, n_jobs=-1)


def lgbm(leaves=7):
    return lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=leaves,
                              min_child_samples=10, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.7, class_weight="balanced", verbose=-1,
                              random_state=SEED)


def zmax_scorer(feature_names, column="z_abs_max"):
    """Label-free score: the largest robust deviation among the key readings
    (instant, or EWMA-smoothed when column="ew_abs_max")."""
    j = list(feature_names).index(column)
    return lambda X: X[:, j]


ZOO = {
    # name: (families, factory) ; factory None -> label-free scorer
    "baseline LR (absolute)": (ABS, lr),
    "baseline RF (absolute)": (ABS, rf),
    "baseline LightGBM (absolute)": (ABS, lgbm),
    "deviation score (no labels)": (DEV, None),
    "EWMA deviation score (no labels)": (MS, "ew_abs_max"),
    "LR (deviation+multiscale+context+physics)": (MS, lr),
    "LR (deviation+context+physics)": (DEV, lr),
    "RF depth3 (deviation+context+physics)": (DEV, lambda: rf(3)),
    "LightGBM (deviation+context+physics)": (DEV, lambda: lgbm(3)),
    "RF depth3 (all families)": (ALL, lambda: rf(3)),
    "LightGBM (all families + multiscale)": (ALLMS, lgbm),
    "RF (all families + multiscale)": (ALLMS, rf),
}
