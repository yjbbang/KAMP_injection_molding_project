"""Chapter 1 numbers: duplication structure, twin labels, per-file scaling."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .load import LABEL, feature_columns, load_labeled, load_unlabeled, to_shots


def twin_structure(product: str) -> dict:
    df = load_labeled(product)
    feats = [c for c in df.columns if c not in ("row_id", LABEL)]
    key = df[feats].round(6).astype(str).agg("|".join, axis=1)
    sizes = key.map(key.value_counts())
    # distance between the two rows of a pair
    last = {}
    dist = []
    for i, k in enumerate(key):
        if k in last:
            dist.append(i - last[k])
        last[k] = i
    y = df[LABEL].values
    fail_rows = np.where(y == 1)[0]
    twin_pass = 0
    for i in fail_rows:
        twins = [j for j in np.where(key.values == key.values[i])[0] if j != i]
        twin_pass += int(all(y[j] == 0 for j in twins))
    shots = to_shots(df)
    return {
        "rows": int(len(df)),
        "fail_rows": int(y.sum()),
        "shots": int(len(shots)),
        "fail_shots": int(shots["y"].sum()),
        "shots_both_parts_fail": int((shots["n_fail"] == 2).sum()),
        "pair_rows": int((sizes == 2).sum()),
        "single_rows": int((sizes == 1).sum()),
        "pair_distance_1": int(sum(d == 1 for d in dist)),
        "pair_distance_max": int(max(dist)),
        "fail_rows_with_pass_twin": twin_pass,
    }


def scaling_check(product: str) -> pd.DataFrame:
    lab, unl = load_labeled(product), load_unlabeled(product)
    feats = [c for c in lab.columns if c not in ("row_id", LABEL)]
    return pd.DataFrame(
        {
            "labeled_mean": lab[feats].mean().round(4),
            "labeled_std": lab[feats].std(ddof=0).round(4),
            "labeled_nunique": lab[feats].nunique(),
            "unlabeled_mean": unl[feats].mean().round(4),
            "unlabeled_std": unl[feats].std(ddof=0).round(4),
            "unlabeled_nunique": unl[feats].nunique(),
        }
    )


def row_level_f1_ceiling(product: str) -> dict:
    """Best row-level F1 any function of the 24 features can reach.

    Identical inputs get identical scores, so a pair with one failed part is
    either both-positive (1 TP + 1 FP) or both-negative (1 FN). Enumerate the
    number of mixed pairs flagged, taking pure-fail pairs first.
    """
    shots = to_shots(load_labeled(product))
    pure = shots[shots["n_fail"] == shots["n_parts"]]
    mixed = shots[(shots["n_fail"] > 0) & (shots["n_fail"] < shots["n_parts"])]
    tp_pure, fp_pure = int(pure["n_fail"].sum()), 0
    total_pos = int(shots["n_fail"].sum())
    best = (0.0, 0)
    for k in range(len(mixed) + 1):
        sub = mixed.iloc[:k]
        tp = tp_pure + int(sub["n_fail"].sum())
        fp = fp_pure + int((sub["n_parts"] - sub["n_fail"]).sum())
        fn = total_pos - tp
        f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
        if f1 > best[0]:
            best = (f1, k)
    return {"row_f1_ceiling": round(best[0], 4), "mixed_pairs_flagged": best[1],
            "pure_fail_shots": int(len(pure)), "mixed_shots": int(len(mixed))}


if __name__ == "__main__":
    for p in ("cn7", "rg3"):
        print(p, twin_structure(p))
        print(p, row_level_f1_ceiling(p))
        print(scaling_check(p).to_string())


# ---- raw-data diagnosis (external KAMP files) --------------------------------
def raw_summary(product: str) -> dict:
    """Numbers for chapter 1 that need the raw files: sides, reasons, sessions,
    competition-row mapping, placeholder share and recipes in the stream."""
    from .deploy import placeholder_mask, recipe_key
    s = pd.read_csv(ROOT_PROC / f"shots_labeled_{product}.csv", parse_dates=["ts"])
    u = pd.read_csv(ROOT_PROC / f"shots_stream_{product}.csv", parse_dates=["ts"])
    junk = placeholder_mask(u)
    fails = s[s["y"] == 1]
    return {
        "labeled_shots": int(len(s)), "labeled_parts": int(s["n_parts"].sum()),
        "fail_shots": int(s["y"].sum()), "fail_parts": int(s["n_fail"].sum()),
        "fail_parts_LH": int(s["fail_lh"].sum()), "fail_parts_RH": int(s["fail_rh"].sum()),
        "both_sides_fail_shots": int((s["n_fail"] == 2).sum()),
        "reasons": fails["reason"].value_counts().to_dict(),
        "sessions": int(s["session"].nunique()), "days": int(s["ts"].dt.date.nunique()),
        "period": [str(s["ts"].min()), str(s["ts"].max())],
        "median_cycle_gap_s": float(s.loc[s["gap_s"] < 600, "gap_s"].median()),
        "competition_shots": int(s["in_competition"].sum()), "competition_fail_shots": int(s.loc[s["in_competition"], "y"].sum()),
        "forward_test_shots": int((~s["in_competition"]).sum()), "forward_test_fail_shots": int(s.loc[~s["in_competition"], "y"].sum()),
        "stream_shots": int(len(u)), "stream_rows": int(u["n_parts"].sum()),
        "stream_placeholder_shots": int(junk.sum()), "stream_placeholder_rows": int(u.loc[junk, "n_parts"].sum()),
        "stream_recipes": recipe_key(u[~junk]).value_counts().head(8).to_dict(),
        "labeled_recipes": recipe_key(s).value_counts().to_dict(),
        "stream_period": [str(u["ts"].min()), str(u["ts"].max())],
    }


from .load import ROOT as _ROOT  # noqa: E402
ROOT_PROC = _ROOT / "data" / "processed"

# readings whose names promise an order the values must keep (an average cannot exceed the maximum)
ACCURACY_RULES = [("Average_Screw_RPM", "Max_Screw_RPM"), ("Average_Back_Pressure", "Max_Back_Pressure"),
                  ("Filling_Time", "Injection_Time")]


def quality_index(product: str) -> pd.DataFrame:
    """The five data-quality indices of the KAMP 「사출성형기 AI 데이터셋」 guidebook, in %:
    completeness (cells present), uniqueness (rows not repeating another row's 24 readings),
    validity (rows that are moulding shots, not equipment-idle records), consistency (readings
    on the same scale in the labelled and the unlabelled file) and accuracy (rows keeping the
    order the names promise, ACCURACY_RULES). Columns: the competition files as given, and the
    shot tables the pipeline works on (restored units, one row per shot, idle records set apart)."""
    from .deploy import placeholder_mask
    from .raw import FEATURES
    lab, unl = load_labeled(product), load_unlabeled(product)
    feats = [c for c in lab.columns if c not in ("row_id", LABEL)]
    s = pd.read_csv(ROOT_PROC / f"shots_labeled_{product}.csv")
    u = pd.read_csv(ROOT_PROC / f"shots_stream_{product}.csv")
    real = u[~placeholder_mask(u)]
    idle_rows = int(u.loc[placeholder_mask(u), "n_parts"].sum())
    comp = s[s["in_competition"]]

    def accuracy(t):
        bad = np.zeros(len(t), bool)
        for low, high in ACCURACY_RULES:
            bad |= (t[low] > t[high]).to_numpy()
        return 100 * (1 - bad.mean())

    # each file was z-standardised on its own rows (the unlabelled one with its idle records): a
    # reading is on the same scale in both only where the two files' mean and spread agree
    def stats(t):
        w = t["n_parts"].to_numpy(float)
        m = np.average(t[FEATURES], axis=0, weights=w)
        sd = np.sqrt(np.average((t[FEATURES] - m) ** 2, axis=0, weights=w))
        return pd.Series(m, FEATURES), pd.Series(sd, FEATURES)
    (ml, sl), (mu, su) = stats(comp), stats(u)
    same = [c for c in FEATURES if c in feats and abs(ml[c] - mu[c]) <= 0.1 * max(sl[c], 1e-9) and 0.9 <= su[c] / max(sl[c], 1e-9) <= 1.1]
    rows = {
        "완전성": [100 * (1 - lab[feats].isna().to_numpy().mean()), 100 * (1 - unl[feats].isna().to_numpy().mean()),
                 100 * (1 - s[FEATURES].isna().to_numpy().mean()), 100 * (1 - real[FEATURES].isna().to_numpy().mean())],
        "유일성": [100 * (1 - lab.duplicated(subset=feats).mean()), 100 * (1 - unl.duplicated(subset=feats).mean()),
                 100 * (1 - s.duplicated(subset=["ts"]).mean()), 100 * (1 - real.duplicated(subset=["ts"]).mean())],
        "유효성": [100.0, 100 * (1 - idle_rows / len(unl)), 100.0, 100.0],
        "일관성": [100 * len(same) / len(feats)] * 2 + [100.0, 100.0],
        "정확성": [accuracy(comp), accuracy(real), accuracy(s), accuracy(real)],
    }
    return pd.DataFrame(rows, index=["라벨 파일", "비라벨 파일", "라벨 샷 표", "비라벨 성형 샷"]).T.round(1)


def restart_defect_rate(product: str) -> pd.DataFrame:
    """Failed-shot rate by shots since the machine last stopped (errors.STOP_GAP_S)."""
    from .errors import shots_since_stop
    s = pd.read_csv(ROOT_PROC / f"shots_labeled_{product}.csv")
    s["since_stop"] = shots_since_stop(s)
    s["bin"] = pd.cut(s["since_stop"], [-1, 4, 30, 100, 1e9], labels=["0–4", "5–30", "31–100", "100 초과"])
    g = s.groupby("bin", observed=False).agg(shots=("y", "size"), failed=("y", "sum"), both_sides=("n_fail", lambda x: int((x == 2).sum())))
    g["rate"] = g["failed"] / g["shots"]
    return g


def deviation_tests(product: str) -> pd.DataFrame:
    """Is a reading's within-session deviation larger on failed shots? One-sided Mann-Whitney U
    per reading (failed against good shots), rank-biserial effect size, Bonferroni over the readings."""
    from scipy.stats import mannwhitneyu
    from . import features
    s = pd.read_csv(ROOT_PROC / f"shots_labeled_{product}.csv")
    z = features.robust_deviation(s).abs()
    y = s["y"].to_numpy()
    out = []
    for c in z.columns:
        a, b = z.loc[y == 1, c], z.loc[y == 0, c]
        u_stat, p = mannwhitneyu(a, b, alternative="greater")
        out.append({"reading": c, "effect": 2 * u_stat / (len(a) * len(b)) - 1, "p": p, "p_bonferroni": min(1.0, p * len(z.columns))})
    return pd.DataFrame(out).sort_values("p").reset_index(drop=True)


def date_fingerprint(product: str) -> dict:
    """Spearman correlation of each temperature with the production day, labelled shots."""
    from .raw import FEATURES
    s = pd.read_csv(ROOT_PROC / f"shots_labeled_{product}.csv", parse_dates=["ts"])
    day = s["ts"].dt.dayofyear
    return {c: float(s[c].corr(day, method="spearman")) for c in FEATURES if "Temperature" in c and s[c].std() > 0}
