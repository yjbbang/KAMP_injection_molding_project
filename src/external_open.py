"""Outside data beyond KAMP: open injection-moulding and semiconductor sets (CC BY 4.0, see
data/external/open/SOURCES.md), plus the position check on KAMP's lens-mould set.

Every set gets the questions of `external_common` that its labels allow:
  * scatimdata (Arburg injection, single cavity, weight per shot, no pass/fail): a shot is an
    excursion when its weight leaves the session's running median by 3 MAD or more, the
    same robust deviation as for the machine readings; then the label-free deviation score
    and the random-against-session leakage check
  * SECOM (semiconductor, 590 sensors, pass/fail with a time stamp): sessions at 12 h gaps;
    deviation score and leakage check
  * ProBayes (KraussMaffei injection, 30 set-point experiments, NOK label per part): the
    label follows the experiment's set points, so only the leakage check (random against
    experiment hold-out); runs of 12-24 parts are too short for a 20-shot window
  * KAMP lens moulds (8 mould positions per machine, measured lens power against the
    ordered power): does the position shift the measured power, per machine
  * ImPure (two-cavity injection mould, a pass/fail label per cavity per cycle, three trial
    days): how the cycles with one failed part split between the two cavities, with a
    two-sided binomial test against an even split
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import binomtest, kruskal

from . import external_common as common
from . import features
from .load import ROOT

OPEN = ROOT / "data" / "external" / "open"
LENS = ROOT / "data" / "external" / "kamp_raw" / "opt_process" / "raw_data.csv"
SCATIM_READINGS = ["cycle_time", "umschaltvolumen", "maximaler_spritzdruck", "umschaltspritzdruck", "einspritzzeit",
                   "massepolster", "dosierzeit"] + [f"zylinderheizzone_{k}" for k in range(1, 9)] + [
                   "werkzeugheizkreis_1", "oeil_temperatur_ist", "staudruck_ist"]


def scatim(ds: str) -> pd.DataFrame:
    d = pd.read_csv(OPEN / "scatimdata" / f"{ds}_scalar_and_quality.csv", decimal=",").sort_values("cycle_counter")
    d = d.reset_index(drop=True)
    # a start-up record (cycle time 0) or a jump in the cycle counter opens a new run
    d["session"] = ((d["cycle_time"] == 0) | (d["cycle_counter"].diff() > 5)).cumsum()
    d = d[d["cycle_time"] > 0].reset_index(drop=True)
    z = features.robust_deviation(d, ["weight"])["weight"]
    d["y"] = (z.abs() >= 3).astype(int)
    return d


def secom() -> tuple[pd.DataFrame, list[str]]:
    X = pd.read_csv(OPEN / "secom" / "secom.data", sep=r"\s+", header=None)
    lab = pd.read_csv(OPEN / "secom" / "secom_labels.data", sep=" ", header=None, names=["label", "ts"])
    lab["ts"] = pd.to_datetime(lab["ts"], format="%d/%m/%Y %H:%M:%S")
    keep = [c for c in X.columns if X[c].isna().mean() <= 0.05 and X[c].nunique() > 1]
    d = X[keep].fillna(X[keep].median())
    d.columns = [f"s{c}" for c in keep]
    d = pd.concat([d, pd.DataFrame({"ts": lab["ts"], "y": (lab["label"] == 1).astype(int)})], axis=1)
    d = d.sort_values("ts").reset_index(drop=True)
    d["session"] = common.sessions_from_gaps(d["ts"], 12 * 3600)
    return d, [f"s{c}" for c in keep]


def probayes() -> tuple[pd.DataFrame, list[str]]:
    d = pd.read_csv(OPEN / "probayes" / "probayes_scalars.csv").sort_values("MET_TimeCycleStart").reset_index(drop=True)
    readings = [c for c in d.columns if c.startswith("QUA_") and d[c].notna().mean() > 0.95 and d[c].nunique() > 1]
    d[readings] = d[readings].fillna(d[readings].median())
    d["y"] = d["LBL_NOK"].astype(int)
    d["session"] = d["MET_ExperimentNumber"]
    return d, readings


def lens_positions() -> dict:
    """Measured lens power (median of five measurements) minus the ordered power, by mould
    position, machine by machine (machines with at least 2,000 moulds)."""
    d = pd.read_csv(LENS, usecols=["EQUIP_ID", "MOLD_POS", "REAL_POWER", "POWER1", "POWER2", "POWER3", "POWER4", "POWER5"])
    d["dev"] = d[["POWER1", "POWER2", "POWER3", "POWER4", "POWER5"]].median(axis=1) - d["REAL_POWER"]
    d = d.dropna(subset=["dev"])
    d = d[d["dev"].abs() < 3]          # a few entries are off by tens of dioptres: recording errors
    tested, flagged, spreads = 0, 0, []
    for _, g in d.groupby("EQUIP_ID"):
        if len(g) < 2000:
            continue
        tested += 1
        p = kruskal(*[x["dev"].to_numpy() for _, x in g.groupby("MOLD_POS")]).pvalue
        flagged += int(p < 0.05 / d["EQUIP_ID"].nunique())
        med = g.groupby("MOLD_POS")["dev"].median()
        spreads.append(float(med.max() - med.min()))
    return {"moulds": int(len(d)), "machines": int(d["EQUIP_ID"].nunique()), "machines_tested": tested,
            "machines_position_effect": flagged, "median_spread_of_position_medians": float(np.median(spreads))}


def impure() -> dict:
    out = {"cycles": 0, "failed_cavity_1": 0, "failed_cavity_2": 0, "only_cavity_1": 0, "only_cavity_2": 0,
           "both": 0, "by_day": {}}
    for f in sorted((OPEN / "impure").glob("*_ires-labels.csv")):
        d = pd.read_csv(f)
        c1, c2 = d["Cavity 1"] == 1, d["Cavity 2"] == 1
        day = {"cycles": int(len(d)), "only_cavity_1": int((c1 & ~c2).sum()), "only_cavity_2": int((~c1 & c2).sum()),
               "both": int((c1 & c2).sum())}
        out["by_day"][f.name.split(" all stages")[0]] = day
        out["cycles"] += day["cycles"]
        out["failed_cavity_1"] += int(c1.sum())
        out["failed_cavity_2"] += int(c2.sum())
        for k in ("only_cavity_1", "only_cavity_2", "both"):
            out[k] += day[k]
    one_sided = out["only_cavity_1"] + out["only_cavity_2"]
    out["binomial_p_one_sided_split"] = float(binomtest(out["only_cavity_1"], one_sided, 0.5).pvalue)
    return out


def run() -> dict:
    out = {}
    for ds in ("ds1", "ds3"):
        d = scatim(ds)
        readings = [c for c in SCATIM_READINGS if c in d]      # the two sets log slightly different readings
        r = common.deviation(d, readings)
        r.update(common.leakage(d, readings))
        out[f"scatim_{ds}"] = r
    d, readings = secom()
    r = common.deviation(d, readings)
    r.update(common.leakage(d, readings))
    out["secom"] = r
    d, readings = probayes()
    r = {"rows": int(len(d)), "experiments": int(d["session"].nunique()), "failed": int(d["y"].sum()), "fail_rate": float(d["y"].mean())}
    r.update(common.leakage(d, readings))
    out["probayes"] = r
    if LENS.exists():
        out["kamp_lens_positions"] = lens_positions()
    out["impure"] = impure()
    return out
