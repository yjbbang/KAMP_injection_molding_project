"""Expand a shot table into part rows (LH, RH) and build the hinge model's inputs.

HINGE_CFG is the configuration selected by the sweep (outputs/tables/hinge_sweep.csv):
EWMA-smoothed deviations feed the hinges, a summary of the deviations enters the
process term anchored at coefficient 1 (the label-free score is the prior), and
L2 = 0.1. `design` and `fit_hinge` are the single place this is defined so the
experiments, the deployment scoring and the report use the same model.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import KEY
from .hier import ShotCavityModel

HINGE_CFG = {"inputs": "ewma", "summary": True, "anchor": True, "l2": 0.1, "tau_init": 3.0, "pooled": True}
VARIANTS = {
    "shot-cavity hinge (proposed)": {},
    "shot-cavity hinge, per-product": {"pooled": False},
    "shot-cavity hinge, instant deviations": {"inputs": "instant", "summary": False, "anchor": False, "l2": 1e-3},
    "shot-cavity hinge, process term only": {"use_cavity": False},
    "shot-cavity hinge, cavity term only": {"use_process": False},
}
PRODUCTS = ("cn7", "rg3")


def group_ids(product: str):
    """Cavity index of a product's LH and RH in the pooled model."""
    i = PRODUCTS.index(product)
    return (2 * i, 2 * i + 1)


def design(shots: pd.DataFrame, X: pd.DataFrame, cfg: dict | None = None):
    """Z (hinge inputs), C (context), their names, and the context prior."""
    cfg = {**HINGE_CFG, **(cfg or {})}
    blocks, names = [], []
    if cfg["inputs"] in ("instant", "both"):
        blocks.append(X[["z_" + c for c in KEY]].to_numpy(float)); names += list(KEY)
    if cfg["inputs"] in ("ewma", "both"):
        blocks.append(X[["ew_" + c for c in KEY]].to_numpy(float)); names += ["ew_" + c for c in KEY]
    Z = np.hstack(blocks)
    ctx = [X["log_gap"].to_numpy(float), X["shot_in_session"].to_numpy(float) / 100.0]
    cnames = ["log_gap", "pos"]
    prior = None
    if cfg["summary"]:
        ctx += [np.log1p(np.abs(Z).max(1)), np.log1p(np.abs(Z).mean(1))]
        cnames += ["log_zmax", "log_zmean"]
        prior = {"log_zmax": 1.0} if cfg["anchor"] else None
    return Z, np.column_stack(ctx), names, cnames, prior


def expand(shots: pd.DataFrame, X: pd.DataFrame, cfg: dict | None = None):
    Z, C, names, cnames, prior = design(shots, X, cfg)
    n = len(shots)
    Zp, Cp = np.vstack([Z, Z]), np.vstack([C, C])
    side = np.r_[np.zeros(n, int), np.ones(n, int)]
    yp = np.r_[shots["fail_lh"].to_numpy(), shots["fail_rh"].to_numpy()].astype(int)
    shot = np.r_[np.arange(n), np.arange(n)]
    return Zp, Cp, side, yp, shot


def fit_hinge(shots: pd.DataFrame, X: pd.DataFrame, train_idx, cfg: dict | None = None) -> ShotCavityModel:
    """Fit on the parts of the shots in train_idx (one product, 2 cavities)."""
    cfg = {**HINGE_CFG, **(cfg or {})}
    Z, C, names, cnames, prior = design(shots, X, cfg)
    Zp, Cp, side, yp, shot = expand(shots, X, cfg)
    m = np.isin(shot, np.asarray(train_idx))
    model = ShotCavityModel(names, cnames, l2=cfg["l2"], tau_init=cfg["tau_init"], ctx_prior=prior,
                            use_process=cfg.get("use_process", True), use_cavity=cfg.get("use_cavity", True))
    return model.fit(Zp[m], Cp[m], side[m], yp[m])


def fit_hinge_pooled(data: dict, train_idx: dict, cfg: dict | None = None) -> ShotCavityModel:
    """One process term shared by both products (same machine, deviations in
    MAD units), one cavity term per product x side (4 cavities).

    data[product] = (shots, X); train_idx[product] = shot indices to train on.
    """
    cfg = {**HINGE_CFG, **(cfg or {})}
    Zs, Cs, sides, ys = [], [], [], []
    for p in PRODUCTS:
        shots, X = data[p]
        Zp, Cp, side, yp, shot = expand(shots, X, cfg)
        m = np.isin(shot, np.asarray(train_idx[p]))
        Zs.append(Zp[m]); Cs.append(Cp[m]); sides.append(side[m] + 2 * PRODUCTS.index(p)); ys.append(yp[m])
    _, _, names, cnames, prior = design(data[PRODUCTS[0]][0], data[PRODUCTS[0]][1], cfg)
    model = ShotCavityModel(names, cnames, l2=cfg["l2"], tau_init=cfg["tau_init"], ctx_prior=prior,
                            use_process=cfg.get("use_process", True), use_cavity=cfg.get("use_cavity", True),
                            n_groups=4, group_names=[f"{p}-{s}" for p in PRODUCTS for s in ("LH", "RH")])
    return model.fit(np.vstack(Zs), np.vstack(Cs), np.concatenate(sides), np.concatenate(ys))


def load_all():
    """{product: (shots, X)} for both products."""
    from . import features
    from .load import ROOT
    out = {}
    for p in PRODUCTS:
        s = pd.read_csv(ROOT / "data" / "processed" / f"shots_labeled_{p}.csv", parse_dates=["ts"])
        out[p] = (s, features.build(s))
    return out


def fit_for(product: str, train_idx, cfg: dict | None = None, data: dict | None = None):
    """Fit the configured model for `product`: pooled (other product's competition
    rows always in the training set) or per-product. Returns (model, groups)."""
    cfg = {**HINGE_CFG, **(cfg or {})}
    data = data or load_all()
    if not cfg["pooled"]:
        return fit_hinge(data[product][0], data[product][1], train_idx, cfg), (0, 1)
    tr = {}
    for p in PRODUCTS:
        s = data[p][0]
        tr[p] = np.asarray(train_idx) if p == product else np.where(s["in_competition"].to_numpy())[0]
    return fit_hinge_pooled(data, tr, cfg), group_ids(product)
