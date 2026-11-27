"""Unified evaluation: models x protocols x products, shot level and part level.

Protocols
  random   stratified 5-fold (what most reports use; leaks the day)
  day      leave-one-day-out
  session  leave-one-session-out
  forward  train on the competition's labelled rows (first days), test on the
           later raw sessions that the competition file does not contain
Outputs
  outputs/tables/experiments.csv      one row per (product, model, protocol)
  outputs/oof/{product}_{protocol}.csv  out-of-fold shot probabilities per model
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import cv, features, parts
from .cv import best_threshold, summarise
from .load import ROOT
from .models import ZOO, zmax_scorer
from .parts import VARIANTS

OUT = ROOT / "outputs"
PROTOCOLS = ("random", "day", "session", "forward")


def splits_for(protocol, shots, y):
    if protocol == "forward":
        tr = np.where(shots["in_competition"].to_numpy())[0]
        te = np.where(~shots["in_competition"].to_numpy())[0]
        return [(tr, te)]
    return cv.folds(protocol, shots, y)


def run_hier(shots, X, splits, cfg=None, product=None, data=None):
    """Returns shot-level OOF prob and part-level (p, flag, y)."""
    Zp, Cp, side, yp, shot = parts.expand(shots, X, cfg)
    Z, C, _, _, _ = parts.design(shots, X, cfg)
    ps = np.full(len(shots), np.nan)
    pp = np.full(len(yp), np.nan)
    flag = np.zeros(len(yp), int)
    for tr, te in splits:
        trp, tep = np.isin(shot, tr), np.isin(shot, te)
        m, groups = parts.fit_for(product, tr, cfg, data)
        gside = np.where(side == 0, groups[0], groups[1])
        pp[tep] = m.predict_parts(Zp[tep], Cp[tep], gside[tep])["p"]
        ps[te] = m.predict_shot(Z[te], C[te], groups)
        thr = best_threshold(yp[trp], m.predict_parts(Zp[trp], Cp[trp], gside[trp])["p"])
        flag[tep] = (pp[tep] >= thr).astype(int)
    return ps, (pp, flag, yp)


def rank_ensemble(oof, members, splits):
    """Average of within-fold ranks of the members' OOF scores."""
    from scipy.stats import rankdata
    out = np.full(len(oof), np.nan)
    for _, te in splits:
        r = np.mean([rankdata(oof[m].to_numpy()[te]) for m in members], axis=0)
        out[te] = r / len(te)
    return out


def run(products=("cn7", "rg3"), protocols=PROTOCOLS):
    rows = []
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    (OUT / "oof").mkdir(parents=True, exist_ok=True)
    data = parts.load_all()
    for p in products:
        shots, X_all = data[p]
        y = shots["y"].to_numpy()
        for proto in protocols:
            splits = splits_for(proto, shots, y)
            test_idx = np.unique(np.concatenate([te for _, te in splits]))
            oof = pd.DataFrame({"shot_id": shots["shot_id"], "ts": shots["ts"], "y": y,
                                "n_fail": shots["n_fail"], "reason": shots["reason"], "session": shots["session"]})
            for mname, (fams, factory) in ZOO.items():
                Xf = features.build(shots, fams)
                X = Xf.to_numpy()
                if factory is None or isinstance(factory, str):
                    r = cv.cross_val(None, X, y, splits, scorer=zmax_scorer(Xf.columns, factory or "z_abs_max"))
                else:
                    r = cv.cross_val(factory(), X, y, splits)
                m = summarise(y[test_idx], r["p"][test_idx], r["flag"][test_idx])
                rows.append({"product": p, "protocol": proto, "model": mname, "level": "shot",
                             "n_test": len(test_idx), "positives": int(y[test_idx].sum()), **m})
                oof[mname] = r["p"]
            for hname, cfg in VARIANTS.items():
                ps, (pp, flag, yp) = run_hier(shots, X_all, splits, cfg, product=p, data=data)
                ok = ~np.isnan(ps)
                thr_flag = np.zeros(len(y), int)  # shot-level flag from part flags
                n = len(shots)
                thr_flag = ((flag[:n] + flag[n:]) > 0).astype(int)
                m = summarise(y[ok], ps[ok], thr_flag[ok])
                rows.append({"product": p, "protocol": proto, "model": hname, "level": "shot",
                             "n_test": int(ok.sum()), "positives": int(y[ok].sum()), **m})
                okp = ~np.isnan(pp)
                mp = summarise(yp[okp], pp[okp], flag[okp])
                rows.append({"product": p, "protocol": proto, "model": hname, "level": "part",
                             "n_test": int(okp.sum()), "positives": int(yp[okp].sum()), **mp})
                oof[hname] = ps
            ens = "rank ensemble (EWMA score + hinge + LR)"
            oof[ens] = rank_ensemble(oof, ["EWMA deviation score (no labels)", "shot-cavity hinge (proposed)", "LR (deviation+multiscale+context+physics)"], splits)
            flag = np.zeros(len(y), int)
            for tr, te in splits:
                flag[te] = (oof[ens].to_numpy()[te] >= np.quantile(oof[ens].to_numpy()[te], 0.97)).astype(int)
            m = summarise(y[test_idx], oof[ens].to_numpy()[test_idx], flag[test_idx])
            rows.append({"product": p, "protocol": proto, "model": ens, "level": "shot", "n_test": len(test_idx), "positives": int(y[test_idx].sum()), **m})
            oof.to_csv(OUT / "oof" / f"{p}_{proto}.csv", index=False, encoding="utf-8-sig", lineterminator="\n")
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "tables" / "experiments.csv", index=False, encoding="utf-8-sig", lineterminator="\n")
    return table


if __name__ == "__main__":
    t = run()
    pd.set_option("display.width", 250)
    for (p, lvl), g in t[t.level == "shot"].groupby(["product", "level"]):
        print("=" * 30, p, lvl)
        print(g.pivot(index="model", columns="protocol", values=["auc", "ap", "f1"]).round(3).to_string())
    print(t[t.level == "part"].pivot(index=["product", "model"], columns="protocol", values=["auc", "ap", "f1"]).round(3).to_string())
