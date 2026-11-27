"""One command reproduces everything: python run_all.py

Steps (each writes into data/processed or outputs/):
  1 raw       shot tables from the competition CSVs + KAMP original files
  2 diag      chapter-1 numbers (twins, ceiling, scaling, raw summary)
  3 exp       model x protocol table and out-of-fold scores
  4 assets    hinge rules, calibration, budget curves, alarm simulation
  5 stream    predictions for the competition's unlabelled rows
  5 external  checks on outside data (airtlab, KAMP predictive maintenance, die casting, lens moulds,
              open sets scatimdata, SECOM, ProBayes)
  6 figs      all figures
  7 results   outputs/results.json; outputs/last_run.md records the run
Name steps to rerun only those (python run_all.py stream figs). Every run ends with step 7.
"""
from __future__ import annotations

import src  # noqa: F401  (sets BLAS thread limits before numpy loads)
import json
import sys
import time

import numpy as np
import pandas as pd

from src import calibrate, deploy, diagnosis, errors, experiments, external, features, figures, parts, raw
from src.load import ROOT

OUT = ROOT / "outputs"
PRODUCTS = ("cn7", "rg3")
np.random.seed(20261008)


STEP_T: list[tuple[str, float]] = []   # (step number, start time) for the per-step durations in results.json


def step(name):
    STEP_T.append((name.split()[0], time.time()))
    print(f"[{time.strftime('%H:%M:%S')}] {name}", flush=True)


def step_seconds() -> dict:
    """Seconds per step, split into the main pipeline and the outside-data checks (steps 5b-5e),
    which are extra validation rather than part of preprocessing, training, inference and output."""
    now = time.time()
    per = {k: (STEP_T[i + 1][1] if i + 1 < len(STEP_T) else now) - t for i, (k, t) in enumerate(STEP_T)}
    ext = sum(v for k, v in per.items() if k in ("5b", "5c", "5d", "5e"))
    return {"per_step": {k: round(v, 1) for k, v in per.items()}, "external_checks": round(ext, 1),
            "main_pipeline": round(now - T0 - ext, 1)}


def assets(results):
    data = parts.load_all()
    for p in PRODUCTS:
        s, X = data[p]
        tr = s["in_competition"].to_numpy()
        # hinge model on the competition rows -> rules
        model, train = deploy.fit_hier(p, data=data)
        json.dump(model.rules(), open(OUT / f"hinge_rules_{p}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        # calibration: inner leave-session-out on the training rows gives the calibration scores,
        # Venn-ABERS then maps the forward-test scores; reliability is measured on the forward test
        Z, C, _, _, _ = parts.design(s, X)
        cal = deploy.calibration_set(p, data)
        te = ~tr
        raw_te = model.predict_shot(Z[te], C[te], model.groups_)
        va, p0, p1 = calibrate.venn_abers(cal[0], cal[1], raw_te)
        y_te = s.loc[te, "y"].to_numpy()
        wide = (p1 - p0) > deploy.WIDE_INTERVAL
        results[p]["calibration"] = {
            "venn_abers_mean_width": float(np.mean(p1 - p0)), "venn_abers_max_width": float(np.max(p1 - p0)),
            "wide_interval": deploy.WIDE_INTERVAL, "forward_shots": int(len(y_te)), "forward_wide_shots": int(wide.sum()),
            "forward_fail_shots": int(y_te.sum()), "forward_wide_fail_shots": int(y_te[wide].sum()),
            "forward_mean_pred": float(va.mean()), "forward_base_rate": float(y_te.mean()),
            "reliability": calibrate.reliability(y_te, va),
            "auc_ci95": calibrate.bootstrap_ci(y_te, raw_te, "auc"), "ap_ci95": calibrate.bootstrap_ci(y_te, raw_te, "ap"),
        }
        json.dump(results[p]["calibration"], open(OUT / f"calibration_{p}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        # inspection budget on the forward test, per model
        o = pd.read_csv(OUT / "oof" / f"{p}_forward.csv")
        results[p]["budget"] = {m: deploy.budget_curve(o.y, o[m]).to_dict("records") for m in
                                ["baseline RF (absolute)", "deviation score (no labels)", "EWMA deviation score (no labels)", "LR (deviation+multiscale+context+physics)", "shot-cavity hinge (proposed)", "rank ensemble (EWMA score + hinge + LR)"]}
        # alarm simulation on the label-free deviation score, threshold = 99th pct of training shots
        thr = float(np.quantile(X.loc[tr, "z_abs_max"], 0.99))
        sims = {}
        for persist in (1, 2, 3):
            sim = deploy.alarm_simulation(s, X["z_abs_max"].to_numpy(), thr, persist)
            sim.to_csv(OUT / "tables" / f"alarm_{p}_persist{persist}.csv", index=False, encoding="utf-8-sig", lineterminator="\n")
            sims[f"persistence_{persist}"] = {
                "sessions_with_fails": int((sim.fails > 0).sum()),
                "alarmed_before_or_at_first_fail": int(((sim.fails > 0) & sim.lead_shots.notna() & (sim.lead_shots >= 0)).sum()),
                "false_alarm_sessions": int(((sim.fails == 0) & sim.first_alarm_shot.notna()).sum()),
                "sessions_without_fails": int((sim.fails == 0).sum()),
                "leads": sim.loc[sim.fails > 0, ["session", "first_fail_shot", "first_alarm_shot", "lead_shots"]].to_dict("records"),
            }
        results[p]["alarm"] = {"threshold": thr, **sims}
        # label-free scores against the process-deviation target (both parts failed)
        from sklearn.metrics import roc_auc_score, average_precision_score
        both = (s["n_fail"] == 2).astype(int).to_numpy()
        results[p]["label_free_both_parts"] = ({"positives": int(both.sum()),
                                                "instant_auc": float(roc_auc_score(both, X["z_abs_max"])), "instant_ap": float(average_precision_score(both, X["z_abs_max"])),
                                                "ewma_auc": float(roc_auc_score(both, X["ew_abs_max"])), "ewma_ap": float(average_precision_score(both, X["ew_abs_max"]))}
                                               if both.sum() else {"positives": 0})
        # what deviates on each failed shot, and what the random-split baseline attends to
        sig = errors.deviation_signature(p)
        sig.to_csv(OUT / "tables" / f"deviation_signature_{p}.csv", index=False, encoding="utf-8-sig", lineterminator="\n")
        both = sig[sig.sides == "LHRH"]
        results[p]["signature"] = {"fail_shots": int(len(sig)), "both_side_shots": int(len(both)),
                                   "both_side_mean_deviating": float(both.n_deviating.mean()) if len(both) else None,
                                   "single_side_mean_deviating": float(sig[sig.sides != "LHRH"].n_deviating.mean()),
                                   "single_side_zero_deviating": int((sig[sig.sides != "LHRH"].n_deviating == 0).sum())}
        fp_ = errors.fingerprint_attribution(p)
        fp_.to_csv(OUT / "tables" / f"fingerprint_shap_{p}.csv", index=False, encoding="utf-8-sig", lineterminator="\n")
        results[p]["fingerprint"] = {"temperature_share": fp_.attrs["share_temperature"], "top": fp_.to_dict("records")}
        # error breakdown at a 5% budget on the forward test
        oo = errors.load_oof(p, "forward")
        _, tabs = errors.breakdown(oo, "shot-cavity hinge (proposed)", 0.05)
        results[p]["errors_forward_5pct"] = {k: v.to_dict() for k, v in tabs.items() if k != "confusion"} | {"confusion": tabs["confusion"].to_dict()}


def stream(results):
    data = parts.load_all()
    for p in PRODUCTS:
        model, train = deploy.fit_hier(p, data=data)
        sc = deploy.score_stream(p, model, train, deploy.calibration_set(p, data))
        rows = deploy.stream_rows(p, sc)
        rows.to_csv(OUT / f"predictions_unlabeled_{p}.csv", index=False, encoding="utf-8-sig", lineterminator="\n")
        shots = sc[(sc.side == "LH") & (sc.status == "scored")]
        results[p]["stream"] = {"rows": int(len(rows)), "status_counts": rows["status"].value_counts().to_dict(),
                                "scored_top1pct_threshold": float(np.nanquantile(rows.loc[rows.status == "scored", "part_prob"], 0.99)),
                                "scored_shots": int(len(shots)), "interval_wide_shots": int(shots["interval_wide"].sum()),
                                "in_training_rows": int(rows["in_training"].sum()), "in_training_shots": int(sc.loc[sc.side == "LH", "in_training"].sum())}


T0 = time.time()


def _dump(results):
    json.dump(results, open(OUT / "results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)


STEPS = ["raw", "diag", "exp", "assets", "stream", "external", "figs", "results"]


def main(steps=None):
    steps = steps or STEPS
    unknown = [s for s in steps if s not in STEPS]
    if unknown:
        sys.exit(f"unknown step {' '.join(unknown)}; steps are {' '.join(STEPS)}")
    results = {p: {} for p in PRODUCTS}
    if (OUT / "results.json").exists():
        results = json.load(open(OUT / "results.json", encoding="utf-8"))
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    originals = [raw.EXT / f for f in ("moldset_labeled.csv", "labeled_data.csv", "unlabeled_data.csv")]
    if "raw" in steps and not all(f.exists() for f in originals):
        step("1 raw shot tables: KAMP original files absent, using the shipped data/processed tables")
    elif "raw" in steps:
        step("1 raw shot tables"); raw.build_all()
    if "diag" in steps:
        step("2 diagnosis")
        for p in PRODUCTS:
            results[p]["twins"] = diagnosis.twin_structure(p)
            results[p]["ceiling"] = diagnosis.row_level_f1_ceiling(p)
            results[p]["raw"] = diagnosis.raw_summary(p)
            diagnosis.scaling_check(p).to_csv(OUT / "tables" / f"scaling_{p}.csv", encoding="utf-8-sig", lineterminator="\n")
            q = diagnosis.quality_index(p)
            q.to_csv(OUT / "tables" / f"quality_index_{p}.csv", encoding="utf-8-sig", lineterminator="\n")
            r = diagnosis.restart_defect_rate(p)
            r.to_csv(OUT / "tables" / f"restart_defect_rate_{p}.csv", encoding="utf-8-sig", lineterminator="\n")
            t = diagnosis.deviation_tests(p)
            t.to_csv(OUT / "tables" / f"deviation_tests_{p}.csv", index=False, encoding="utf-8-sig", lineterminator="\n")
            results[p]["quality_index"] = q.to_dict()
            results[p]["restart_defect_rate"] = r.reset_index().astype({"bin": str}).to_dict("records")
            results[p]["deviation_tests"] = t.to_dict("records")
            results[p]["date_fingerprint"] = diagnosis.date_fingerprint(p)
    if "exp" in steps:
        step("3 experiments"); t = experiments.run()
        for p in PRODUCTS:
            results[p]["experiments"] = t[t["product"] == p].drop(columns=["product"]).to_dict("records")
    if "assets" in steps:
        step("4 assets"); assets(results); _dump(results)
    if "stream" in steps:
        step("5 stream predictions"); stream(results); _dump(results)
    if "external" in steps and not external.PATH.exists():
        step("5b skipped: airtlab file absent, keeping results.json values")
    elif "external" in steps:
        step("5b external check (airtlab)")
        t = external.run()
        t.to_csv(OUT / "tables" / "external_airtlab.csv", index=False, encoding="utf-8-sig", lineterminator="\n")
        results.setdefault("external", {})["airtlab"] = ({"n": t.attrs["n"], "waste": t.attrs["waste"], "z_abs_max_auc": t.attrs["z_abs_max_auc"],
                                           "best_absolute": t.sort_values("auc_absolute").iloc[-1].to_dict(),
                                           "best_deviation": t.iloc[0].to_dict()})
    if "external" in steps:
        from src import external_diecast, external_pdm
        results.setdefault("external", {})
        if external_pdm.PATH.exists():
            step("5c external transfer (KAMP predictive-maintenance stream)")
            results["external"]["pdm"] = external_pdm.run(results["cn7"]["alarm"]["threshold"])
        else:
            step("5c skipped: KAMP predictive-maintenance file absent, keeping results.json values")
        if external_diecast.PATH.exists():
            step("5d external transfer (KAMP die-casting quality, labelled)")
            results["external"]["diecast"] = external_diecast.run()
        else:
            step("5d skipped: KAMP die-casting file absent, keeping results.json values")
        from src import external_open
        if (external_open.OPEN / "SOURCES.md").exists():
            step("5e open data (scatimdata, SECOM, ProBayes, ImPure) and KAMP lens-mould positions")
            results["external"]["open"] = external_open.run()
        else:
            step("5e skipped: open data folder absent, keeping results.json values")
    if "figs" in steps:
        step("6 figures")
        try:
            figures.all_figures()
        except Exception as e:  # kaleido renders through a Chrome build; without one the shipped figures stay
            print(f"   figures not regenerated ({type(e).__name__}: {e}); outputs/figures/ keeps the shipped PNGs."
                  " Run `plotly_get_chrome` once to enable this step.")
    step("7 results.json")
    exp_path = OUT / "tables" / "experiments.csv"
    if exp_path.exists():  # the experiments step may have been run on its own
        t = pd.read_csv(exp_path)
        for p in PRODUCTS:
            results[p]["experiments"] = t[t["product"] == p].drop(columns=["product"]).to_dict("records")
    results["_run"] = {"finished": time.strftime("%Y-%m-%d %H:%M:%S"), "seconds": round(time.time() - T0, 1),
                       "python": sys.version.split()[0], "steps": steps, "seconds_by_part": step_seconds()}
    json.dump(results, open(OUT / "results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    (OUT / "last_run.md").write_text(
        f"# 실행 기록\n\n마지막 실행 {results['_run']['finished']}, 단계 {' '.join(steps)}, 소요 {results['_run']['seconds']} 초"
        f"(본 과정 {results['_run']['seconds_by_part']['main_pipeline']} 초, 외부 데이터 검증 {results['_run']['seconds_by_part']['external_checks']} 초),"
        f" Python {results['_run']['python']}.\n", encoding="utf-8")
    sp = results["_run"]["seconds_by_part"]
    print("done in %.0f s (main pipeline %.0f s, outside-data checks %.0f s)" % (time.time() - T0, sp["main_pipeline"], sp["external_checks"]))


if __name__ == "__main__":
    main(sys.argv[1:] or None)
