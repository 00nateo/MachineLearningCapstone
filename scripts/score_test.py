#!/usr/bin/env python
"""Score the frozen fold-3 test period once, from saved predictions only.

Nothing is trained, thresholded or selected here; the models, cutoffs and primary
comparisons are fixed in results/test/TEST_FREEZE.md (written before this ran).

  Hotspot:    LightGBM and PyTorch top-decile calls vs the seasonal-naive and 4-week-average
              baselines (recomputed on the split with baseline.py's rule). Day-block bootstrap
              intervals and paired gaps, calibration, per-condition, monthly and yearly F1.
  Conformal:  global split conformal on the LightGBM hotspot probabilities, q fit on the
              calibrate rows before CAL_SPLIT (as in conformal.py), applied unchanged to
              Jul-Dec 2024 (reference) and to the scored split, overall and by year.
  Surge:      saved calls of LightGBM full/deployable and PyTorch original/improved vs strict
              persistence and surged-last-hour, by prior state (onset / continuation) and
              condition, with paired day-block intervals. The off-venue event model is compared
              with PyTorch improved on its own (off-venue) rows.

--split calibrate reruns the same code on 2024 to check it reproduces the reported numbers;
those outputs go to data/results/check_calibrate/ and are not copied to results/.
Outputs: data/results/test/{city}_{fold}_test_*.csv

Usage: python scripts/score_test.py [--city nyc] [--fold fold3] [--split test] [--boot 1000]
"""
import argparse
import shutil
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from baseline import PROC_ML, RESULTS, top_decile_call
from conformal import ALPHAS, CAL_SPLIT, conformal_q, prediction_sets, summarize
from evaluate import CONDITIONS, FLAGS, bootstrap, calibration, conditions, monthly, prf
from evaluate_surge import phase_masks, scores
from model_data import artifact_tag
from surge_data import VOLUME_FLOOR, attach_history
from surge_data import tag as surge_tag

ROOT = Path(__file__).resolve().parents[1]
HOTSPOT_MODELS = ("lightgbm", "torch")
SURGE_MODELS = {  # name -> (model, variant, run_name)
    "lightgbm_full": ("lightgbm", "full", ""),
    "lightgbm_deployable": ("lightgbm", "deployable", ""),
    "torch_original": ("torch", "full", ""),
    "torch_improved": ("torch", "full", "improved"),
}
OFFVENUE = ("torch", "deployable", "events_offvenue")
SURGE_GAPS = [("torch_improved", "persistence_label"), ("lightgbm_full", "persistence_label"),
              ("lightgbm_full", "surged_last_hour"), ("torch_improved", "lightgbm_full"),
              ("lightgbm_deployable", "lightgbm_full")]
PHASES = ("all", "onset", "continuation")


def read_split(path, split):
    return pd.read_parquet(path, filters=[("split", "==", split)])


def condition_masks(d):
    yield "all", np.ones(len(d), dtype=bool)
    for name, flag in CONDITIONS.items():
        yield name, (~d["extreme_flag"] if flag is None else d[flag]).to_numpy(bool)


# ---------------------------------------------------------------- hotspot
def split_baselines(con, city, fold, split):
    """baseline.py's seasonal-naive / 4-week-average scores and per-hour top-decile calls."""
    src = PROC_ML / f"{city}_features.parquet"
    df = con.execute(f"""
        WITH s AS (
            SELECT zone, hour, {fold} AS split, pickup_lag168,
                   (pickup_lag168 + lag(pickups, 336) OVER w + lag(pickups, 504) OVER w
                    + lag(pickups, 672) OVER w) / 4.0 AS avg_4wk
            FROM read_parquet('{src}') WINDOW w AS (PARTITION BY zone ORDER BY hour))
        SELECT * FROM s WHERE split = ? ORDER BY hour, zone""", [split]).df()
    out = []
    for model, col in (("seasonal_naive", "pickup_lag168"), ("avg_4wk", "avg_4wk")):
        d = df.assign(score=df[col].astype(float).fillna(-1.0))
        d["call"] = top_decile_call(con, d)
        out.append(d[["zone", "hour", "score", "call"]].assign(model=model))
    return pd.concat(out, ignore_index=True)


def hotspot_frame(con, city, fold, split):
    cols = ["model", "zone", "hour", "hotspot", "score", "call", *FLAGS]
    frames = [read_split(PROC_ML / f"{artifact_tag(city, fold, m)}_pred.parquet", split).assign(model=m)
              for m in HOTSPOT_MODELS]
    ref = frames[0][["zone", "hour", "hotspot", *FLAGS]]
    for f in frames[1:]:
        if len(f) != len(ref) or not f[["zone", "hour"]].merge(ref[["zone", "hour"]]).shape[0] == len(ref):
            raise ValueError("Hotspot prediction files cover different rows")
    base = split_baselines(con, city, fold, split).merge(ref, on=["zone", "hour"], validate="many_to_one")
    if len(base) != 2 * len(ref):
        raise ValueError("Baseline rows do not match the model rows")
    df = pd.concat([f[cols] for f in frames] + [base[cols]], ignore_index=True)
    df[["hotspot", "call", *FLAGS]] = df[["hotspot", "call", *FLAGS]].astype(bool)
    return df


def yearly(df, label="hotspot"):
    d = df.assign(year=df["hour"].dt.year, tp=df["call"] & df[label],
                  fp=df["call"] & ~df[label], fn=~df["call"] & df[label])
    g = d.groupby(["model", "year"])[["tp", "fp", "fn"]].sum().reset_index()
    g["precision"], g["recall"], g["f1"] = prf(g["tp"], g["fp"], g["fn"])
    return g


def score_hotspot(con, city, fold, split, n_boot, out):
    df = hotspot_frame(con, city, fold, split)
    ci, days = bootstrap(df, n_boot, model="lightgbm")
    ci_torch, _ = bootstrap(df, n_boot, model="torch")
    ci = pd.concat([ci, ci_torch[ci_torch["metric"] == "f1 gap"]], ignore_index=True)
    lgb = df[df["model"] == "lightgbm"]
    tab, brier, ece = calibration(df, "lightgbm")
    cond, mon, yr = conditions(df), monthly(df), yearly(df)
    stem = out / f"{city}_{fold}_{split}_hotspot"
    ci.to_csv(f"{stem}_ci.csv", index=False)
    tab.assign(**{f"brier_{k}": v for k, v in brier.items()}, ece=ece).to_csv(f"{stem}_calibration.csv", index=False)
    cond.to_csv(f"{stem}_conditions.csv", index=False)
    mon.to_csv(f"{stem}_monthly.csv", index=False)
    yr.to_csv(f"{stem}_yearly.csv", index=False)
    print(f"\n=== HOTSPOT {city} {fold} {split}: {lgb.shape[0]:,} zone-hours, {days} days, "
          f"hotspot rate {lgb['hotspot'].mean():.3f}\n" + ci.round(4).to_string(index=False)
          + f"\n\nLightGBM Brier {brier['all']:.4f} (normal {brier['normal']:.4f}, extreme {brier['extreme']:.4f}), "
            f"ECE {ece:.4f}\n\nF1 by condition:\n"
          + cond.pivot_table(index="condition", columns="model", values="f1").round(3).to_string()
          + "\n\nF1 by year:\n" + yr.pivot_table(index="year", columns="model", values="f1").round(3).to_string(),
          flush=True)


# ---------------------------------------------------------------- conformal
def score_conformal(city, fold, split, out, cal_split=CAL_SPLIT):
    p = pd.read_parquet(PROC_ML / f"{artifact_tag(city, fold, 'lightgbm')}_pred.parquet")
    p[["hotspot", *FLAGS]] = p[["hotspot", *FLAGS]].astype(bool)
    cal = p[(p["split"] == "calibrate") & (p["hour"] < cal_split)]
    s_cal = np.where(cal["hotspot"].to_numpy(), 1 - cal["score"].to_numpy(), cal["score"].to_numpy())
    periods = {"2024H2 reference": p[(p["split"] == "calibrate") & (p["hour"] >= cal_split)]}
    if split != "calibrate":
        ev = p[p["split"] == split]
        periods[split] = ev
        for year, g in ev.groupby(ev["hour"].dt.year):
            periods[f"{split} {year}"] = g
    rows = []
    for alpha in ALPHAS:
        q = conformal_q(s_cal, alpha)
        for period, ev in periods.items():
            has_hot, has_not = prediction_sets(ev["score"].to_numpy(), q)
            for name, mask in condition_masks(ev):
                if mask.any():
                    rows.append(dict(alpha=alpha, q=q, period=period, condition=name,
                                     **summarize(ev[mask], has_hot[mask], has_not[mask])))
    res = pd.DataFrame(rows)
    res.to_csv(out / f"{city}_{fold}_{split}_conformal.csv", index=False)
    show = ["coverage", "coverage_hotspot", "abstain_rate", "accuracy_when_confident", "confident_miss_rate"]
    a05 = res[(res["alpha"] == 0.05) & res["condition"].isin(["all", "major event", "NWS warning", "extreme (any)"])]
    print(f"\n=== CONFORMAL (q fit on {len(cal):,} calibrate rows before {cal_split}), alpha = 0.05\n"
          + a05.set_index(["period", "condition"])[["n", *show]].round(3).to_string()
          + "\n\nAll rows, alpha sweep:\n"
          + res[res["condition"] == "all"].pivot_table(index="alpha", columns="period", values="coverage").round(3).to_string(),
          flush=True)


# ---------------------------------------------------------------- surge
def surge_lag_inputs(con, city, fold, split):
    """ratio_lag1 exactly as surge_data.load builds it (row lag over the joined table)."""
    return con.execute(f"""
        WITH j AS (
            SELECT f.zone, f.hour, f.{fold} AS split, s.baseline AS surge_baseline,
                   lag(s.ratio, 1) OVER w AS ratio_lag1
            FROM read_parquet(?) f JOIN read_parquet(?) s USING (zone, hour)
            WINDOW w AS (PARTITION BY f.zone ORDER BY f.hour))
        SELECT zone, hour, ratio_lag1 FROM j WHERE surge_baseline >= {VOLUME_FLOOR} AND split = ?
    """, [str(PROC_ML / f"{city}_features.parquet"), str(PROC_ML / f"{city}_surge.parquet"), split]).df()


def surge_frame(con, city, fold, split):
    cols = ["model", "zone", "hour", "y", "score", "call", "previous_surge", *FLAGS]
    frames = {}
    for name, (model, variant, run) in SURGE_MODELS.items():
        pred = read_split(PROC_ML / f"{surge_tag(city, fold, model, variant, run)}_pred.parquet", split)
        frames[name] = attach_history(con, pred, city).assign(model=name)
    ref = frames["torch_improved"]
    keys = ref[["zone", "hour"]]
    for name, f in frames.items():
        if len(f) != len(ref) or len(f[["zone", "hour"]].merge(keys)) != len(ref):
            raise ValueError(f"{name} covers different surge rows than torch_improved")
    base = ref[["zone", "hour", "y", "previous_surge", *FLAGS]].merge(
        surge_lag_inputs(con, city, fold, split), on=["zone", "hour"], how="left", validate="one_to_one")
    persist = base.assign(model="persistence_label", score=base["previous_surge"].fillna(0))
    persist["call"] = persist["score"] >= 0.5
    last = base.assign(model="surged_last_hour", score=base["ratio_lag1"].fillna(0))
    last["call"] = last["score"] >= 1.5
    df = pd.concat([f[cols] for f in frames.values()] + [persist[cols], last[cols]], ignore_index=True)
    df[["y", "call", *FLAGS]] = df[["y", "call", *FLAGS]].astype(bool)
    return df


def surge_metrics(df, by_year=False):
    rows = []
    groups = df.groupby([df["model"], df["hour"].dt.year]) if by_year else df.groupby("model")
    for key, d in groups:
        model, year = key if by_year else (key, None)
        y, s, c = d["y"].to_numpy(), d["score"].to_numpy(), d["call"].to_numpy()
        for phase, pmask in phase_masks(d).items():
            for cond, cmask in (condition_masks(d) if not by_year else [("all", np.ones(len(d), bool))]):
                m = pmask & cmask
                if m.any():
                    rows.append(dict(model=model, **({"year": year} if by_year else {}), phase=phase,
                                     condition=cond, **scores(y[m], s[m], c[m])))
    return pd.DataFrame(rows)


def daily_counts(df, days):
    d = df.assign(day=df["hour"].dt.normalize(), tp=df["call"] & df["y"],
                  fp=df["call"] & ~df["y"], fn=~df["call"] & df["y"])
    g = d.groupby(["model", "day"])[["tp", "fp", "fn"]].sum()
    return {m: g.loc[m].reindex(days, fill_value=0).to_numpy().T for m in df["model"].unique()}


def surge_bootstrap(df, n_boot, gaps, seed=42):
    """Day-block intervals per model/phase and paired gaps on the same resampled days."""
    days = pd.DatetimeIndex(sorted(df["hour"].dt.normalize().unique()))
    idx = np.random.default_rng(seed).integers(0, len(days), size=(n_boot, len(days)))
    masks = phase_masks(df)
    rows = []
    for phase in PHASES:
        counts = daily_counts(df[masks[phase]], days)
        point, boot = {}, {}
        for model, (tp, fp, fn) in counts.items():
            pts = prf(tp.sum(), fp.sum(), fn.sum())
            bts = prf(tp[idx].sum(axis=1), fp[idx].sum(axis=1), fn[idx].sum(axis=1))
            for metric, pt, bt in zip(("precision", "recall", "f1"), pts, bts):
                rows.append(dict(phase=phase, comparison=model, metric=metric, estimate=float(pt),
                                 ci_low=np.percentile(bt, 2.5), ci_high=np.percentile(bt, 97.5)))
            point[model], boot[model] = pts[2], bts[2]
        for a, b in gaps:
            if a in boot and b in boot:
                gap = boot[a] - boot[b]
                rows.append(dict(phase=phase, comparison=f"{a} minus {b}", metric="f1 gap",
                                 estimate=float(point[a] - point[b]),
                                 ci_low=np.percentile(gap, 2.5), ci_high=np.percentile(gap, 97.5)))
    return pd.DataFrame(rows), len(days)


def score_surge(con, city, fold, split, n_boot, out):
    df = surge_frame(con, city, fold, split)
    met, yr = surge_metrics(df), surge_metrics(df, by_year=True)
    mon = monthly(df.rename(columns={"y": "hotspot"}))
    ci, days = surge_bootstrap(df, n_boot, SURGE_GAPS)
    stem = out / f"{city}_{fold}_{split}_surge"
    met.to_csv(f"{stem}_metrics.csv", index=False)
    yr.to_csv(f"{stem}_yearly.csv", index=False)
    mon.to_csv(f"{stem}_monthly.csv", index=False)
    ci.to_csv(f"{stem}_ci.csv", index=False)
    allc = met[met["condition"] == "all"]
    n_rows = int((df["model"] == "torch_improved").sum())
    print(f"\n=== SURGE {city} {fold} {split}: {n_rows:,} eligible zone-hours, {days} days\n"
          + allc.pivot_table(index="model", columns="phase", values="f1").round(3).to_string()
          + "\n\nRecall by phase:\n"
          + allc.pivot_table(index="model", columns="phase", values="recall").round(3).to_string()
          + "\n\nOverall AUC-PR / precision / recall / F1:\n"
          + allc[allc["phase"] == "all"].set_index("model")[["positives", "auc_pr", "precision", "recall", "f1"]]
              .round(4).to_string()
          + "\n\nPaired F1 gaps (95% day-block):\n"
          + ci[ci["metric"] == "f1 gap"].round(4).to_string(index=False)
          + "\n\nF1 by condition (all phases):\n"
          + met[met["phase"] == "all"].pivot_table(index="condition", columns="model", values="f1").round(3).to_string()
          + "\n\nF1 by year:\n"
          + yr[yr["phase"].isin(["all", "onset"])].pivot_table(index=["phase", "year"], columns="model", values="f1")
              .round(3).to_string(), flush=True)
    score_offvenue(con, city, fold, split, n_boot, df[df["model"] == "torch_improved"], out)


def score_offvenue(con, city, fold, split, n_boot, improved, out):
    path = PROC_ML / f"{surge_tag(city, fold, *OFFVENUE)}_pred.parquet"
    if not path.exists():
        return
    ev = read_split(path, split)
    cols = ["model", "zone", "hour", "y", "score", "call", "previous_surge", *FLAGS]
    ev = ev.assign(model="torch_deployable_events_offvenue")
    same = improved.merge(ev[["zone", "hour"]], on=["zone", "hour"])
    if len(same) != len(ev):
        raise ValueError("Off-venue rows are not a subset of the improved model's rows")
    df = pd.concat([ev[cols], same[cols]], ignore_index=True)
    df[["y", "call", *FLAGS]] = df[["y", "call", *FLAGS]].astype(bool)
    met = surge_metrics(df)
    ci, _ = surge_bootstrap(df, n_boot, [("torch_deployable_events_offvenue", "torch_improved")])
    stem = out / f"{city}_{fold}_{split}_surge_offvenue"
    met.to_csv(f"{stem}_metrics.csv", index=False)
    ci.to_csv(f"{stem}_ci.csv", index=False)
    print(f"\n=== OFF-VENUE EVENT MODEL vs improved on the same {len(ev):,} rows\n"
          + met[met["condition"].isin(["all", "major event"])]
              .pivot_table(index=["condition", "phase"], columns="model", values="f1").round(3).to_string()
          + "\n" + ci[ci["metric"] == "f1 gap"].round(4).to_string(index=False), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--city", default="nyc")
    ap.add_argument("--fold", default="fold3")
    ap.add_argument("--split", default="test", choices=["test", "calibrate"])
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--only", nargs="+", choices=["hotspot", "conformal", "surge"],
                    default=["hotspot", "conformal", "surge"])
    a = ap.parse_args()
    out = RESULTS / ("test" if a.split == "test" else "check_calibrate")
    out.mkdir(parents=True, exist_ok=True)
    with duckdb.connect() as con:
        if "hotspot" in a.only:
            score_hotspot(con, a.city, a.fold, a.split, a.boot, out)
        if "conformal" in a.only:
            score_conformal(a.city, a.fold, a.split, out)
        if "surge" in a.only:
            score_surge(con, a.city, a.fold, a.split, a.boot, out)
    if a.split == "test":
        dest = ROOT / "results" / "test"
        dest.mkdir(parents=True, exist_ok=True)
        for f in sorted(out.glob(f"{a.city}_{a.fold}_test_*.csv")):
            shutil.copy2(f, dest / f.name)
        print(f"\n-> {out} (copied to {dest})")


if __name__ == "__main__":
    main()
