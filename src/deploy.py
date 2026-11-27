"""Chapter 4: turning scores into plant actions.

* score_stream   scores the competition's unlabelled rows (71k parts) with the
                 model trained on the labelled period, after sorting each shot
                 into: placeholder record (not a moulding shot), out-of-recipe
                 (the machine ran a recipe the model never saw -> abstain), or
                 scored. Only scored shots carry probabilities. A scored shot
                 also gets its Venn-ABERS probability interval; a wide one keeps
                 the shot in the priority order but marks its probability as
                 not to be read on its own.
* stream_rows    one row per competition row id, with the inspection order and
                 the inspect / pass call for the scored rows.
* budget_curve   recall reached when the plant inspects the top x% of shots.
* alarm_simulation  runs a persistence alarm on each labelled session and
                 reports lead time to the first failure and false alarms.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import calibrate, features, parts, raw
from .load import ROOT

PROC = ROOT / "data" / "processed"


def placeholder_mask(shots: pd.DataFrame) -> np.ndarray:
    """Records logged while the machine was not moulding: barrel heaters read 0
    and the times are integer placeholders (5.00 / 6.00 s)."""
    return ((shots["Barrel_Temperature_1"] == 0) | (shots["Filling_Time"].isin([5.0, 6.0]) & (shots["Barrel_Temperature_1"] < 100))).to_numpy()


def recipe_key(shots: pd.DataFrame) -> pd.Series:
    return (shots["Barrel_Temperature_1"].round(-1).astype(int).astype(str) + "C/" + shots["Cycle_Time"].round(0).astype(int).astype(str) + "s")


SETPOINTS = ["Barrel_Temperature_1", "Barrel_Temperature_2", "Barrel_Temperature_3", "Barrel_Temperature_4",
             "Barrel_Temperature_5", "Barrel_Temperature_6", "Max_Injection_Speed", "Plasticizing_Position",
             "Cushion_Position", "Cycle_Time", "Max_Injection_Pressure"]
OOD_MARGIN = 0.5  # fraction of the training range added on both ends
# A Venn-ABERS interval wider than this (10 percentage points, ten times the CN7 shot defect
# rate) is too wide to decide on the probability itself; the shot keeps its rank. On the CN7
# forward test the wide shots hold 5 of the 6 failed shots for any cut from 0.05 to 0.3
# (39 to 21 shots).
WIDE_INTERVAL = 0.1
# Share of the scored shots sent to inspection first (pred_fail = 1). Both parts of a shot go
# together: ranked on their own, the parts of a cavity that never failed in training fall behind
# their sibling in the same shot (RG3 LH on the forward test: part AUC 0.57, shot AUC 0.92).
INSPECT_BUDGET = 0.02


def recipe_envelope(train_shots: pd.DataFrame) -> pd.DataFrame:
    lo, hi = train_shots[SETPOINTS].min(), train_shots[SETPOINTS].max()
    w = OOD_MARGIN * (hi - lo) + 1e-6
    return pd.DataFrame({"lo": lo - w, "hi": hi + w})


def out_of_recipe(shots: pd.DataFrame, envelope: pd.DataFrame) -> np.ndarray:
    """True when any setpoint-like reading leaves the training envelope: the
    machine is running a recipe the model never saw, so it abstains."""
    x = shots[SETPOINTS]
    return ((x < envelope["lo"]) | (x > envelope["hi"])).any(axis=1).to_numpy()


def fit_hier(product: str, train_mask=None, cfg=None, data=None):
    data = data or parts.load_all()
    s = data[product][0]
    if train_mask is None:
        train_mask = s["in_competition"].to_numpy()
    model, groups = parts.fit_for(product, np.where(train_mask)[0], cfg, data)
    model.groups_ = groups
    return model, s[train_mask]


def calibration_set(product: str, data=None) -> tuple[np.ndarray, np.ndarray]:
    """Shot scores and labels to calibrate against: each competition session scored by the
    hinge model fitted on the other competition sessions (leave-session-out)."""
    data = data or parts.load_all()
    s, X = data[product]
    tr = s["in_competition"].to_numpy()
    Z, C, _, _, _ = parts.design(s, X)
    cal = np.full(len(s), np.nan)
    for ses in np.unique(s.loc[tr, "session"]):
        fit = tr & (s["session"].to_numpy() != ses)
        hold = tr & (s["session"].to_numpy() == ses)
        m, groups = parts.fit_for(product, np.where(fit)[0], data=data)
        cal[hold] = m.predict_shot(Z[hold], C[hold], groups)
    return cal[tr], s.loc[tr, "y"].to_numpy()


def score_stream(product: str, model, train_shots: pd.DataFrame, cal=None) -> pd.DataFrame:
    """One row per shot and cavity. `cal` = (scores, labels) from `calibration_set`: scored
    shots then also get the Venn-ABERS probability, its interval and the `interval_wide` mark.
    Probabilities are left empty off the scored shots, deviation scores on placeholder records.
    `in_training` marks the shots that are also in the competition's labelled file (same time,
    same readings): the model was fitted on them."""
    u = pd.read_csv(PROC / f"shots_stream_{product}.csv", parse_dates=["ts"])
    seen = u["ts"].isin(train_shots["ts"]).to_numpy()
    ph = placeholder_mask(u)
    env = recipe_envelope(train_shots)
    status = np.where(ph, "placeholder", np.where(out_of_recipe(u, env), "out_of_recipe", "scored"))
    sc = status == "scored"
    # Placeholder records sit between the moulding shots (half of the CN7 rows). Pauses, sessions
    # and the deviation windows belong to the moulding shots alone: counted with the records, a
    # shot would follow a 5 s pause and be compared with barrel heaters reading 0.
    real = raw._sessionise(u.loc[~ph].drop(columns=["gap_s", "session", "shot_in_session"]).reset_index(drop=True))
    at = np.where(~ph)[0]                     # row of `u` for each moulding shot, same order
    Xr = features.build(real)
    Zr, Cr, _, _, _ = parts.design(real, Xr)
    groups = getattr(model, "groups_", (0, 1))

    def spread(values):
        full = np.full(len(u), np.nan)
        full[at] = values
        return full

    shot_p = np.where(sc, spread(model.predict_shot(Zr, Cr, groups)), np.nan)
    va = np.full((3, len(u)), np.nan)
    if cal is not None:
        va[:, sc] = calibrate.venn_abers(cal[0], cal[1], shot_p[sc])
    wide = pd.array(np.where(np.isnan(va[0]), None, (va[2] - va[1]) > WIDE_INTERVAL), dtype="boolean")
    dev = spread(Xr["z_abs_max"].to_numpy(float))
    ew = spread(Xr["ew_abs_max"].to_numpy(float))
    out = []
    for side, name in ((0, "LH"), (1, "RH")):
        r = model.predict_parts(Zr, Cr, np.full(len(real), groups[side]))
        out.append(pd.DataFrame({"shot_id": u["shot_id"], "ts": u["ts"], "side": name, "status": status, "in_training": seen,
                                 "deviation_score": dev, "ewma_deviation_score": ew,
                                 "process_prob": np.where(sc, spread(r["process"]), np.nan), "cavity_prob": np.where(sc, spread(r["cavity"]), np.nan),
                                 "part_prob": np.where(sc, spread(r["p"]), np.nan), "shot_prob": shot_p,
                                 "shot_prob_calibrated": va[0], "shot_prob_low": va[1], "shot_prob_high": va[2],
                                 "interval_wide": wide, "row_ids": u["row_ids"]}))
    return pd.concat(out).sort_values(["ts", "side"]).reset_index(drop=True)


def stream_rows(product: str, scored: pd.DataFrame) -> pd.DataFrame:
    """One row per competition row id (Unnamed: 0 in moldset_unlabeled_*.csv). Scored rows get
    `priority` (shot probability first, then the part's own, 1 = inspect first) and `pred_fail`
    (1 for both parts of the top `INSPECT_BUDGET` share of scored shots)."""
    key = pd.read_csv(PROC / f"parts_stream_{product}.csv", usecols=["row_id", "shot_id", "side"])
    o = key.merge(scored.drop(columns=["row_ids"]), on=["shot_id", "side"], how="left").sort_values("row_id").reset_index(drop=True)
    m = (o["status"] == "scored").to_numpy()
    order = o[m].sort_values(["shot_prob", "part_prob", "row_id"], ascending=[False, False, True]).index
    o["priority"] = pd.array([pd.NA] * len(o), dtype="Int64")
    o.loc[order, "priority"] = np.arange(1, len(order) + 1)
    shots = o[m].drop_duplicates("shot_id").sort_values(["shot_prob", "row_id"], ascending=[False, True])["shot_id"]
    top = set(shots.head(max(1, int(round(INSPECT_BUDGET * len(shots))))))
    o["pred_fail"] = pd.array([pd.NA] * len(o), dtype="Int64")
    o.loc[m, "pred_fail"] = o.loc[m, "shot_id"].isin(top).astype(int).to_numpy()
    return o


def budget_curve(y, p, budgets=(0.005, 0.01, 0.02, 0.05, 0.10, 0.20)):
    y, p = np.asarray(y), np.asarray(p)
    ok = np.isfinite(p)
    y, p = y[ok], p[ok]
    order = np.argsort(-p)
    rows = []
    for b in budgets:
        k = max(1, int(round(b * len(y))))
        rows.append({"budget": b, "inspected": k, "caught": int(y[order[:k]].sum()), "of": int(y.sum()), "recall": float(y[order[:k]].sum() / max(1, y.sum()))})
    return pd.DataFrame(rows)


def alarm_simulation(shots: pd.DataFrame, score: np.ndarray, threshold: float, persistence: int = 1):
    """Alarm when `score` >= threshold on `persistence` consecutive shots of a session."""
    s = shots.assign(score=score)
    rows = []
    for ses, g in s.groupby("session"):
        hot = (g["score"] >= threshold).to_numpy()
        run = np.zeros(len(g), int)
        for i in range(len(g)):
            run[i] = run[i - 1] + 1 if (i and hot[i]) else int(hot[i])
        alarm_idx = np.where(run >= persistence)[0]
        fail_idx = np.where(g["y"].to_numpy() == 1)[0]
        first_alarm = int(alarm_idx[0]) if len(alarm_idx) else None
        first_fail = int(fail_idx[0]) if len(fail_idx) else None
        rows.append({"session": ses, "shots": len(g), "fails": int(g["y"].sum()), "first_fail_shot": first_fail,
                     "first_alarm_shot": first_alarm, "alarm_shots": int((run >= persistence).sum()),
                     "lead_shots": (first_fail - first_alarm) if (first_fail is not None and first_alarm is not None) else None})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    for p in ("cn7", "rg3"):
        model, train = fit_hier(p)
        sc = score_stream(p, model, train)
        print("=" * 30, p, sc["status"].value_counts().to_dict())
        print(sc[sc.status == "scored"].nlargest(5, "part_prob")[["ts", "side", "deviation_score", "process_prob", "cavity_prob", "part_prob"]].to_string(index=False))
        s = pd.read_csv(PROC / f"shots_labeled_{p}.csv", parse_dates=["ts"])
        X = features.build(s)
        thr = np.quantile(X.loc[s.in_competition, "z_abs_max"], 0.99)
        print("alarm threshold (99th pct of training deviation score): %.2f" % thr)
        print(alarm_simulation(s, X["z_abs_max"].to_numpy(), thr, persistence=1).to_string(index=False))
