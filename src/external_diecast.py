"""Labelled transfer check: KAMP 「주조 품질보증 AI 데이터셋」 (die casting).

Different process (aluminium die casting), same structure as ours: one shot,
two cavities, per-cavity inspector defect types, shots logged in order with a
per-lot Shot counter (no clock). We ask the same questions as for CN7/RG3:
does the label-free EWMA deviation score rank failed shots, is a both-cavity
failure a process event while a one-cavity failure is a cavity event, and does
the shot-cavity hinge model (fitted here from scratch, lot hold-out) beat an
absolute-reading baseline on unseen lots.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold

from . import features
from .hier import ShotCavityModel
from .load import ROOT

PATH = ROOT / "data" / "external" / "kamp_raw" / "diecast_qa" / "data" / "DieCasting_Quality_Raw_Data.csv"
READINGS = ["Velocity_1", "Velocity_2", "Velocity_3", "High_Velocity", "Cylinder_Pressure", "Rapid_Rise_Time",
            "Biscuit_Thickness", "Clamping_Force", "Cycle_Time", "Pressure_Rise_Time", "Casting_Pressure", "Spray_Time"]
DEFECT_TYPES = ["Short_Shot", "Bubble", "Exfoliation", "Blow_Hole", "Stain", "Dent", "Deformation", "Contamination",
                "Impurity", "Crack", "Scratch", "Buring_Mark", "Inclusions"]


def load() -> pd.DataFrame:
    d = pd.read_csv(PATH, header=1)
    d.columns = [c.strip() for c in d.columns]  # the file has stray spaces in a few names
    d = d.rename(columns={"id": "row_id"})
    for c in READINGS:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["fail_c1"] = (d[[f"{t}_1" for t in DEFECT_TYPES]].fillna(0).sum(axis=1) > 0).astype(int)
    d["fail_c2"] = (d[[f"{t}_2" for t in DEFECT_TYPES]].fillna(0).sum(axis=1) > 0).astype(int)
    d["short_shot"] = ((d["Short_Shot_1"].fillna(0) + d["Short_Shot_2"].fillna(0)) > 0).astype(int)
    d["n_fail"] = d["fail_c1"] + d["fail_c2"]
    d["y"] = (d["n_fail"] > 0).astype(int)
    # sessions: the per-lot Shot counter restarts, product type changes, or a long cycle gap
    d["session"] = ((d["Shot"].diff().fillna(1) < 0) | (d["Product_Type"] != d["Product_Type"].shift())).cumsum()
    d["shot_in_session"] = d.groupby("session").cumcount()
    d["gap_s"] = d["Cycle_Time"].fillna(d["Cycle_Time"].median())
    d.loc[d["shot_in_session"] == 0, "gap_s"] = np.inf
    return d


def scores(d: pd.DataFrame) -> pd.DataFrame:
    z = features.robust_deviation(d, READINGS)
    ew = z.groupby(d["session"]).transform(lambda x: x.ewm(alpha=features.EWMA_ALPHA).mean())
    return pd.DataFrame({"z_abs_max": z.abs().max(axis=1), "ew_abs_max": ew.abs().max(axis=1), "ew_abs_mean": ew.abs().mean(axis=1),
                         **{"ew_" + c: ew[c] for c in READINGS}, "log_gap": np.log1p(d["gap_s"].replace(np.inf, 1e6)),
                         "pos": d["shot_in_session"].clip(upper=100) / 100.0})


def run() -> dict:
    d = load()
    S = scores(d)
    y, both, ss = d["y"].to_numpy(), (d["n_fail"] == 2).astype(int).to_numpy(), d["short_shot"].to_numpy()
    out = {"shots": int(len(d)), "products": int(d["Product_Type"].nunique()), "sessions": int(d["session"].nunique()),
           "fail_shots": int(y.sum()), "both_cavity_fail_shots": int(both.sum()), "short_shot_shots": int(ss.sum()),
           "fail_parts_cavity1": int(d["fail_c1"].sum()), "fail_parts_cavity2": int(d["fail_c2"].sum())}
    for name, target in (("any_cavity", y), ("both_cavities", both), ("short_shot", ss)):
        out[f"ewma_score_auc_{name}"] = float(roc_auc_score(target, S["ew_abs_max"]))
        out[f"ewma_score_ap_{name}"] = float(average_precision_score(target, S["ew_abs_max"]))
    # deviation signature: how many readings deviate (>3 MAD) on both-cavity vs one-cavity failures
    z = features.robust_deviation(d, READINGS).abs()
    n_dev = (z >= 3).sum(axis=1)
    out["mean_deviating_both"] = float(n_dev[both == 1].mean()) if both.sum() else None
    out["mean_deviating_one"] = float(n_dev[(y == 1) & (both == 0)].mean())
    out["mean_deviating_pass"] = float(n_dev[y == 0].mean())
    # lot hold-out: absolute RF vs hinge (from scratch, per-cavity parts)
    groups = d["session"].to_numpy()
    Xabs = d[READINGS].fillna(d[READINGS].median()).to_numpy()
    Z = S[["ew_" + c for c in READINGS]].to_numpy()
    C = np.column_stack([S["log_gap"], S["pos"], np.log1p(np.abs(Z).max(1)), np.log1p(np.abs(Z).mean(1))])
    n = len(d)
    Zp, Cp = np.vstack([Z, Z]), np.vstack([C, C])
    side = np.r_[np.zeros(n, int), np.ones(n, int)]
    yp = np.r_[d["fail_c1"].to_numpy(), d["fail_c2"].to_numpy()]
    shot = np.r_[np.arange(n), np.arange(n)]
    res = {}
    for proto, splits in (("random", list(StratifiedKFold(5, shuffle=True, random_state=0).split(Xabs, y))),
                          ("lot", [s for s in LeaveOneGroupOut().split(Xabs, y, groups) if y[s[1]].sum() > 0 and len(s[1]) >= 30])):
        p_rf = np.full(n, np.nan); p_h = np.full(n, np.nan)
        for tr, te in splits:
            rf = RandomForestClassifier(300, class_weight="balanced_subsample", min_samples_leaf=3, random_state=0, n_jobs=1).fit(Xabs[tr], y[tr])
            p_rf[te] = rf.predict_proba(Xabs[te])[:, 1]
            m = ShotCavityModel(["ew_" + c for c in READINGS], ["log_gap", "pos", "log_zmax", "log_zmean"], l2=0.1, ctx_prior={"log_zmax": 1.0})
            trp = np.isin(shot, tr)
            m.fit(Zp[trp], Cp[trp], side[trp], yp[trp])
            p_h[te] = m.predict_shot(Z[te], C[te])
        ok = ~np.isnan(p_rf)
        res[proto] = {"n_test": int(ok.sum()), "positives": int(y[ok].sum()),
                      "rf_absolute_auc": float(roc_auc_score(y[ok], p_rf[ok])), "rf_absolute_ap": float(average_precision_score(y[ok], p_rf[ok])),
                      "hinge_auc": float(roc_auc_score(y[ok], p_h[ok])), "hinge_ap": float(average_precision_score(y[ok], p_h[ok])),
                      "ewma_score_auc": float(roc_auc_score(y[ok], S["ew_abs_max"][ok])), "ewma_score_ap": float(average_precision_score(y[ok], S["ew_abs_max"][ok]))}
    out["holdout"] = res
    return out


if __name__ == "__main__":
    import json
    print(json.dumps(run(), indent=1, ensure_ascii=False))
