"""Chapter 3: where the model is right and where it fails.

Works on out-of-fold shot scores (outputs/oof/{product}_{protocol}.csv). A
shot is flagged when its score is in the top `budget` fraction (the inspection
budget the plant can afford). False negatives and false positives are then
broken down by inspector reason, failing side, shots since the machine last
stopped and the pause before the shot.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .load import ROOT

# A pause this long is a stop. The cycle is about 60 s and one skipped cycle reads 118-126 s;
# the CN7 restart that ended in five failed shots (10/27) followed a 598 s pause, inside a
# session (sessions split at 10 min).
STOP_GAP_S = 150


def shots_since_stop(s: pd.DataFrame) -> np.ndarray:
    """0 on the first shot of a session or after a pause of `STOP_GAP_S` or more, then 1, 2, ..."""
    stop = (s["gap_s"].fillna(np.inf) >= STOP_GAP_S) | s["session"].ne(s["session"].shift())
    return s.groupby(stop.cumsum()).cumcount().to_numpy()


def load_oof(product, protocol):
    o = pd.read_csv(ROOT / "outputs" / "oof" / f"{product}_{protocol}.csv", parse_dates=["ts"])
    s = pd.read_csv(ROOT / "data" / "processed" / f"shots_labeled_{product}.csv", parse_dates=["ts"])
    s["since_stop"] = shots_since_stop(s)
    o = o.merge(s[["shot_id", "fail_lh", "fail_rh", "gap_s", "shot_in_session", "since_stop"]], on="shot_id")
    return o


def flag_top(p, budget):
    p = np.asarray(p)
    k = max(1, int(round(budget * np.isfinite(p).sum())))
    thr = np.sort(p[np.isfinite(p)])[::-1][k - 1]
    return (p >= thr).astype(int)


def breakdown(o, model, budget=0.10):
    o = o.dropna(subset=[model]).copy()
    o["flag"] = flag_top(o[model], budget)
    o["outcome"] = np.select([(o.y == 1) & (o.flag == 1), (o.y == 1) & (o.flag == 0), (o.y == 0) & (o.flag == 1)], ["TP", "FN", "FP"], "TN")
    o["side"] = np.select([(o.fail_lh == 1) & (o.fail_rh == 1), o.fail_lh == 1, o.fail_rh == 1], ["both", "LH", "RH"], "-")
    o["position"] = pd.cut(o.since_stop, [-1, 5, 30, 100, 1e9], labels=["0-5", "6-30", "31-100", ">100"])
    o["pause"] = pd.cut(o.gap_s.replace(np.inf, 1e9), [-1, 70, 180, 600, 1e12], labels=["<70s", "70-180s", "3-10min", ">10min"])
    tables = {}
    fails = o[o.y == 1]
    for col in ["reason", "side", "position", "pause"]:
        t = pd.crosstab(fails[col], fails["outcome"]).reindex(columns=["TP", "FN"], fill_value=0)
        t["recall"] = (t["TP"] / (t["TP"] + t["FN"])).round(2)
        tables[f"fails_by_{col}"] = t
    fps = o[o.outcome == "FP"]
    for col in ["position", "pause"]:
        tables[f"fp_by_{col}"] = pd.crosstab(fps[col], fps["outcome"])
        tables[f"good_by_{col}"] = o[o.y == 0][col].value_counts().sort_index().rename("good").to_frame()
    tables["confusion"] = o["outcome"].value_counts()
    return o, tables


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    for p in ("cn7", "rg3"):
        o = load_oof(p, "forward")
        for model in ["shot-cavity hinge (proposed)", "deviation score (no labels)", "baseline RF (absolute)"]:
            _, t = breakdown(o, model, 0.10)
            print("=" * 20, p, model, "| budget 10%:", t["confusion"].to_dict())
            for k in ("fails_by_reason", "fails_by_side", "fails_by_position", "fails_by_pause"):
                print(t[k].to_string())


# ---- attributions --------------------------------------------------------------
def deviation_signature(product: str, min_z: float = 3.0) -> pd.DataFrame:
    """For every failed shot: which readings deviated (instant |z| of `min_z`
    MADs or more), the pause before the shot and the inspector's reason. This is the interaction table:
    startup shots deviate on many readings at once, short shots on the
    fill/speed pair."""
    from . import features
    from .features import KEY
    s = pd.read_csv(ROOT / "data" / "processed" / f"shots_labeled_{product}.csv", parse_dates=["ts"])
    z = features.robust_deviation(s)
    rows = []
    for i in np.where(s["y"] == 1)[0]:
        hits = []
        for c in KEY:
            if abs(z.loc[i, c]) >= min_z:
                hits.append(f"{c}({z.loc[i, c]:+.0f})")
        rows.append({"ts": s.loc[i, "ts"], "session": int(s.loc[i, "session"]), "shot_in_session": int(s.loc[i, "shot_in_session"]),
                     "reason": s.loc[i, "reason"], "sides": ("LH" if s.loc[i, "fail_lh"] else "") + ("RH" if s.loc[i, "fail_rh"] else ""),
                     "pause_s": float(min(s.loc[i, "gap_s"], 1e6)), "n_deviating": len(hits), "deviating_readings": ", ".join(hits)})
    return pd.DataFrame(rows)


def fingerprint_attribution(product: str, top=8) -> pd.DataFrame:
    """Mean |SHAP| of the absolute-reading LightGBM fitted on a random split:
    shows that its score is carried by slowly drifting temperatures (a day
    fingerprint), not by the fill/pack readings that move when a shot fails."""
    import lightgbm as lgb
    from . import features
    from .raw import FEATURES
    s = pd.read_csv(ROOT / "data" / "processed" / f"shots_labeled_{product}.csv", parse_dates=["ts"])
    X = features.build(s, ("absolute",))
    m = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=7, min_child_samples=10, subsample=0.8,
                           subsample_freq=1, colsample_bytree=0.7, class_weight="balanced", verbose=-1, random_state=20261008).fit(X, s["y"])
    contrib = m.predict(X, pred_contrib=True)[:, :-1]
    imp = pd.Series(np.abs(contrib).mean(0), index=FEATURES).sort_values(ascending=False)
    fam = {c: ("temperature" if "Temperature" in c else "fill/pack" if c in ("Filling_Time", "Injection_Time", "Max_Injection_Speed", "Max_Injection_Pressure", "Max_Switch_Over_Pressure", "Cushion_Position") else "other") for c in FEATURES}
    out = imp.head(top).reset_index()
    out.columns = ["reading", "mean_abs_shap"]
    out["family"] = out["reading"].map(fam)
    out.attrs["share_temperature"] = float(imp[[c for c in FEATURES if fam[c] == "temperature"]].sum() / imp.sum())
    return out
