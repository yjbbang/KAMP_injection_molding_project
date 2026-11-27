"""Hinge-model sweep with progress, parallel over configurations.

Axes: which deviations feed the hinges (instant z, EWMA z, both), EWMA alpha,
deviation window, L2, extra linear terms. Scored on CN7 day hold-out and the
CN7 forward test (the RG3 columns are reported, not used for selection).
"""
from __future__ import annotations

import itertools
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score, roc_auc_score

from . import cv, features
from .features import KEY
from .hier import ShotCavityModel
from .load import ROOT

PROC = ROOT / "data" / "processed"


def design(s, X, inputs, alpha, extra, window):
    z = features.robust_deviation(s, window=window)
    g = s["session"]
    ew = z.groupby(g).transform(lambda x: x.ewm(alpha=alpha).mean())
    blocks, names = [], []
    if inputs in ("instant", "both"):
        blocks.append(z.to_numpy()); names += list(KEY)
    if inputs in ("ewma", "both"):
        blocks.append(ew.to_numpy()); names += ["ew_" + k for k in KEY]
    Z = np.hstack(blocks)
    ctx = [X["log_gap"].to_numpy(float), X["shot_in_session"].to_numpy(float) / 100]
    cnames = ["log_gap", "pos"]
    if extra == "summary":
        ctx += [np.log1p(np.abs(Z).max(1)), np.log1p(np.abs(Z).mean(1))]; cnames += ["log_zmax", "log_zmean"]
    C = np.column_stack(ctx)
    return Z, C, names, cnames


def run_config(cfg, data):
    out = dict(cfg)
    for p, (s, X, y, fail_lh, fail_rh) in data.items():
        Z, C, names, cnames = design(s, X, cfg["inputs"], cfg["alpha"], cfg["extra"], cfg["window"])
        prior = {"log_zmax": 1.0} if cfg["anchor"] else None
        n = len(s)
        Zp, Cp = np.vstack([Z, Z]), np.vstack([C, C])
        side = np.r_[np.zeros(n, int), np.ones(n, int)]
        yp = np.r_[fail_lh, fail_rh].astype(int)
        shot = np.r_[np.arange(n), np.arange(n)]
        for proto in ("day", "forward"):
            splits = [(np.where(s.in_competition)[0], np.where(~s.in_competition)[0])] if proto == "forward" else cv.folds(proto, s, y)
            ps = np.full(n, np.nan)
            pp = np.full(2 * n, np.nan)
            for tr, te in splits:
                trp, tep = np.isin(shot, tr), np.isin(shot, te)
                m = ShotCavityModel(names, cnames, l2=cfg["l2"], tau_init=cfg["tau0"], ctx_prior=prior).fit(Zp[trp], Cp[trp], side[trp], yp[trp])
                ps[te] = m.predict_shot(Z[te], C[te])
                pp[tep] = m.predict_parts(Zp[tep], Cp[tep], side[tep])["p"]
            ok, okp = ~np.isnan(ps), ~np.isnan(pp)
            out[f"{p}_{proto}_shot_auc"] = roc_auc_score(y[ok], ps[ok])
            out[f"{p}_{proto}_shot_ap"] = average_precision_score(y[ok], ps[ok])
            out[f"{p}_{proto}_part_auc"] = roc_auc_score(yp[okp], pp[okp])
            out[f"{p}_{proto}_part_ap"] = average_precision_score(yp[okp], pp[okp])
    return out


def run(n_jobs=8):
    data = {}
    for p in ("cn7", "rg3"):
        s = pd.read_csv(PROC / f"shots_labeled_{p}.csv", parse_dates=["ts"])
        data[p] = (s, features.build(s, ("context",)), s["y"].to_numpy(), s["fail_lh"].to_numpy(), s["fail_rh"].to_numpy())
    grid = [dict(inputs=i, alpha=a, window=w, l2=l, tau0=t, extra=e, anchor=an)
            for i, a, w, l, t, e, an in itertools.product(["instant", "ewma", "both"], [0.3, 0.5], [10, 20, 40], [1e-3, 1e-2, 1e-1], [3.0], ["none", "summary"], [False, True])]
    grid = [g for g in grid if not (g["inputs"] == "instant" and g["alpha"] != 0.3) and not (g["anchor"] and g["extra"] != "summary")]
    t0 = time.time()
    rows = Parallel(n_jobs=n_jobs, verbose=5)(delayed(run_config)(g, data) for g in grid)
    t = pd.DataFrame(rows)
    t["select_score"] = t[["cn7_day_shot_auc", "cn7_forward_shot_auc", "cn7_day_shot_ap", "cn7_forward_shot_ap"]].mean(1)
    t = t.sort_values("select_score", ascending=False)
    (ROOT / "outputs" / "tables").mkdir(parents=True, exist_ok=True)
    t.to_csv(ROOT / "outputs" / "tables" / "hinge_sweep.csv", index=False, encoding="utf-8-sig", lineterminator="\n")
    print(f"{len(grid)} configs in {time.time()-t0:.0f}s")
    return t


if __name__ == "__main__":
    t = run(int(sys.argv[1]) if len(sys.argv) > 1 else 8)
    pd.set_option("display.width", 250)
    cols = ["inputs", "alpha", "window", "l2", "extra", "anchor", "select_score", "cn7_day_shot_auc", "cn7_forward_shot_auc", "cn7_forward_shot_ap", "cn7_forward_part_auc", "rg3_day_shot_auc", "rg3_forward_shot_auc", "rg3_forward_shot_ap"]
    print(t[cols].head(15).round(3).to_string(index=False))
    print("mean by inputs:"); print(t.groupby("inputs")[["select_score", "cn7_forward_shot_ap", "cn7_day_shot_auc"]].mean().round(3))
    print("mean by window:"); print(t.groupby("window")[["select_score"]].mean().round(3))
    print("mean by alpha:"); print(t.groupby("alpha")[["select_score"]].mean().round(3))
    print("mean by l2:"); print(t.groupby("l2")[["select_score"]].mean().round(3))
    print("mean by extra:"); print(t.groupby("extra")[["select_score"]].mean().round(3))
    print("mean by anchor:"); print(t.groupby("anchor")[["select_score", "cn7_day_shot_auc", "cn7_forward_shot_ap", "rg3_forward_shot_auc"]].mean().round(3))
