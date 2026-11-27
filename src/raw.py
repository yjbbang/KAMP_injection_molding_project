"""Start from the competition files, restore what their standardisation removed.

Flow (every step is checked with an assert when it runs):
  1. Competition labelled rows (z-scored, no time, no part name) are matched to
     the KAMP original `moldset_labeled.csv`: cn7 = its first 1,211 CN7 rows,
     rg3 = all 1,182 RG3 rows. Standardising those original rows per column
     reproduces the competition values to 1e-6, which fixes the mapping.
  2. Each competition row gets back its physical units (z*sigma+mu, i.e. the
     original value), TimeStamp, LH/RH part name, production order and the
     inspector's Reason. Those rows carry source="competition".
  3. The original `labeled_data.csv` has more inspected shots from the same
     machine and products (later sessions the competition file does not hold).
     After dropping duplicate `_id` records they are appended with
     source="appended" and are used only as the time-forward test set.
  4. Competition unlabelled rows keep their `Unnamed: 0`, which is the row
     number of `unlabeled_data.csv`; joining restores units, time and lot.
  5. LH and RH parts that share a TimeStamp are one shot. Shots are grouped
     into sessions (a pause > 10 min starts a new one).

External data used here: KAMP 「사출성형기 AI 데이터셋」 originals (kamp-ai.kr).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .load import ROOT, RAW, load_labeled

EXT = ROOT / "data" / "external" / "kamp_raw" / "molding"
OUT = ROOT / "data" / "processed"
EQUIP = "S14"
PART_PATTERN = {"cn7": "CN7 W/S SIDE MLD'G", "rg3": "RG3 MOLD'G W/SHLD"}
FEATURES = [
    "Injection_Time", "Filling_Time", "Plasticizing_Time", "Cycle_Time",
    "Clamp_Close_Time", "Cushion_Position", "Plasticizing_Position",
    "Clamp_Open_Position", "Max_Injection_Speed", "Max_Screw_RPM",
    "Average_Screw_RPM", "Max_Injection_Pressure", "Max_Switch_Over_Pressure",
    "Max_Back_Pressure", "Average_Back_Pressure", "Barrel_Temperature_1",
    "Barrel_Temperature_2", "Barrel_Temperature_3", "Barrel_Temperature_4",
    "Barrel_Temperature_5", "Barrel_Temperature_6", "Hopper_Temperature",
    "Mold_Temperature_3", "Mold_Temperature_4",
]
EXTRA = ["Switch_Over_Position"]  # present in the originals, dropped by the competition
META = ["_id", "TimeStamp", "PART_NAME", "PART_FACT_PLAN_DATE", "PART_FACT_SERIAL"]
SESSION_GAP_S = 600


def _side(name: pd.Series) -> pd.Series:
    return name.str.extract(r"(LH|RH)\s*$")[0]


# ---- 1-2. competition labelled rows -> original records ------------------------
def _original_subset(product: str) -> pd.DataFrame:
    mold = pd.read_csv(EXT / "moldset_labeled.csv", index_col=0)
    mold = mold[mold["PART_NAME"].str.startswith(PART_PATTERN[product])].reset_index(drop=True)
    comp = load_labeled(product)
    return mold.iloc[: len(comp)].reset_index(drop=True), comp


def destandardise_table(product: str) -> pd.DataFrame:
    """mu and sigma that turn a competition z back into the physical unit,
    and the check that they do (max |z_restored - z_competition|)."""
    mold, comp = _original_subset(product)
    feats = [c for c in comp.columns if c not in ("row_id", "PassOrFail")]
    x = mold[feats].to_numpy(float)
    mu, sd = x.mean(0), x.std(0)
    z = (x - mu) / np.where(sd == 0, 1, sd)
    err = np.abs(z - comp[feats].to_numpy(float)).max(0)
    return pd.DataFrame({"mu": mu, "sigma": sd, "max_abs_error": err}, index=feats)


def competition_labeled_enriched(product: str) -> pd.DataFrame:
    mold, comp = _original_subset(product)
    tab = destandardise_table(product)
    assert tab["max_abs_error"].max() < 1e-6, f"{product}: competition rows do not match the original subset"
    assert (mold["PassOrFail"].to_numpy() == comp["PassOrFail"].to_numpy()).all(), f"{product}: labels differ"
    out = mold[META + ["Reason"] + FEATURES + EXTRA].copy()
    out.insert(0, "row_id", comp["row_id"].to_numpy())
    out["PassOrFail"] = comp["PassOrFail"].to_numpy()
    out["source"] = "competition"
    return out


# ---- 3. appended original records --------------------------------------------
def appended_original(product: str, exclude_ids) -> pd.DataFrame:
    df = pd.read_csv(EXT / "labeled_data.csv")
    df = df[(df["EQUIP_CD"] == EQUIP) & df["PART_NAME"].str.startswith(PART_PATTERN[product])]
    df = df.drop_duplicates("_id")
    df = df[~df["_id"].isin(exclude_ids)].copy()
    out = df[META + ["Reason"] + FEATURES + EXTRA].copy()
    out.insert(0, "row_id", -1)
    out["PassOrFail"] = (df["PassOrFail"] == "N").astype(int).to_numpy()
    out["source"] = "appended"
    return out


def labeled_parts(product: str) -> pd.DataFrame:
    comp = competition_labeled_enriched(product)
    app = appended_original(product, set(comp["_id"]))
    parts = pd.concat([comp, app], ignore_index=True)
    parts["ts"] = pd.to_datetime(parts["TimeStamp"])
    parts["side"] = _side(parts["PART_NAME"])
    parts["fail"] = parts["PassOrFail"].astype(int)
    return parts.sort_values(["ts", "side"]).reset_index(drop=True)


# ---- 5. parts -> shots -> sessions --------------------------------------------
def _sessionise(shots: pd.DataFrame) -> pd.DataFrame:
    gap = shots["ts"].diff().dt.total_seconds()
    shots["gap_s"] = gap.fillna(np.inf)
    shots["session"] = (shots["gap_s"] > SESSION_GAP_S).cumsum()
    shots["shot_in_session"] = shots.groupby("session").cumcount()
    return shots


def labeled_shots(product: str) -> pd.DataFrame:
    parts = labeled_parts(product)
    agg = {f: (f, "first") for f in FEATURES + EXTRA}
    agg.update(
        PART_FACT_PLAN_DATE=("PART_FACT_PLAN_DATE", "first"),
        PART_FACT_SERIAL=("PART_FACT_SERIAL", "first"),
        n_parts=("side", "size"),
        n_fail=("fail", "sum"),
        fail_lh=("fail", lambda s: int(s[parts.loc[s.index, "side"] == "LH"].sum())),
        fail_rh=("fail", lambda s: int(s[parts.loc[s.index, "side"] == "RH"].sum())),
        reason=("Reason", lambda s: ",".join(sorted(set(s.dropna())))),
        row_ids=("row_id", lambda s: ",".join(str(int(v)) for v in sorted(s) if v >= 0)),
        in_competition=("source", lambda s: bool((s == "competition").all())),
    )
    shots = parts.groupby("ts", as_index=False).agg(**agg)
    shots["y"] = (shots["n_fail"] > 0).astype(int)
    shots = _sessionise(shots)
    shots.insert(0, "shot_id", np.arange(len(shots)))
    return shots


# ---- 4. competition unlabelled rows -> original records -------------------------
def stream_parts(product: str) -> pd.DataFrame:
    comp = pd.read_csv(RAW / f"moldset_unlabeled_{product}.csv").rename(columns={"Unnamed: 0": "row_id"})
    u = pd.read_csv(EXT / "unlabeled_data.csv", index_col=0)
    orig = u.loc[comp["row_id"].to_numpy()].reset_index(drop=True)
    feats = [c for c in comp.columns if c != "row_id"]
    x = orig[feats].to_numpy(float)
    sd = x.std(0)
    z = (x - x.mean(0)) / np.where(sd == 0, 1, sd)
    assert np.abs(z - comp[feats].to_numpy(float)).max() < 1e-6, f"{product}: unlabelled rows do not match the original"
    out = orig[META + ["ERR_FACT_QTY"] + FEATURES + EXTRA].copy()
    out.insert(0, "row_id", comp["row_id"].to_numpy())
    out["ts"] = pd.to_datetime(out["TimeStamp"])
    out["side"] = _side(out["PART_NAME"])
    return out.sort_values(["ts", "side"]).reset_index(drop=True)


def stream_shots(product: str) -> pd.DataFrame:
    u = stream_parts(product)
    agg = {f: (f, "first") for f in FEATURES + EXTRA}
    agg.update(
        PART_FACT_PLAN_DATE=("PART_FACT_PLAN_DATE", "first"),
        PART_FACT_SERIAL=("PART_FACT_SERIAL", "first"),
        ERR_FACT_QTY=("ERR_FACT_QTY", "first"),
        n_parts=("side", "size"),
        row_ids=("row_id", lambda s: ",".join(map(str, sorted(s)))),
    )
    shots = u.groupby("ts", as_index=False).agg(**agg)
    shots = _sessionise(shots)
    shots.insert(0, "shot_id", np.arange(len(shots)))
    return shots


def build_all() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for p in PART_PATTERN:
        destandardise_table(p).to_csv(OUT / f"destandardise_{p}.csv", encoding="utf-8-sig", lineterminator="\n")
        parts = labeled_parts(p)
        parts.to_csv(OUT / f"parts_labeled_{p}.csv", index=False, encoding="utf-8-sig", lineterminator="\n")
        s = labeled_shots(p)
        s.to_csv(OUT / f"shots_labeled_{p}.csv", index=False, encoding="utf-8-sig", lineterminator="\n")
        up = stream_parts(p)
        u = stream_shots(p)
        u.to_csv(OUT / f"shots_stream_{p}.csv", index=False, encoding="utf-8-sig", lineterminator="\n")
        key = up[["row_id", "ts", "side"]].merge(u[["shot_id", "ts"]], on="ts", how="left")
        key.to_csv(OUT / f"parts_stream_{p}.csv", index=False, encoding="utf-8-sig", lineterminator="\n")
        print(p, "parts", len(parts), "(competition", int((parts.source == "competition").sum()), "+ appended",
              int((parts.source == "appended").sum()), ") | shots", len(s), "fail", int(s["y"].sum()),
              "in_competition", int(s["in_competition"].sum()), "| stream shots", len(u), "sessions", u["session"].nunique())


if __name__ == "__main__":
    build_all()
