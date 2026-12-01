#!/usr/bin/env python
"""Event impact profile model: what a scheduled event changes, relative to normal weeks.

Input: data/event_impact/{city}_*.parquet from build_event_impact.py.
Everything the model uses is known before the event: venue, league, weekday, start hour,
estimated length, number of merged events, and the venue/league's typical attendance in the
training years. No trip data from the event night or its control weeks is an input.

  Flow model     per (session, direction, remote zone): extra trips = event - control mean.
                 "Where riders come from" (arrivals) and "where riders go" (departures).
  Profile models per (session, zone in the venue ring, hour offset from start), one model each:
                 extra pickups, local speed change %, rider wait change (s; NYC),
                 fare per mile change %, driver pay per trip-hour change % (NYC),
                 and extra dropoffs at the venue.

Baselines: "no event effect" (zero) and "same as past events here" = training-period mean for
the same venue + league (+ zone, + hour offset), falling back to the venue, then zero.

Split by session start: train < 2024 (Mar 2020 - Jun 2021 already excluded), validation 2024
(early stopping only), test 2025-01 .. 2026-08. Intervals: 1,000 bootstrap resamples of
test sessions. This test period is new for these models; the hotspot/surge freeze in
results/test/ is unrelated.

Outputs: data/event_impact/models/*.txt, results/event_impact/{city}_metrics.csv,
{city}_by_venue.csv, and data/event_impact/{city}_predictions.pkl for export_event_ui.py.

Usage: python scripts/train_event_impact.py --city nyc chicago
"""
import argparse
import pickle
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from build_event_impact import OUT, PRE_H, POST_H, ROOT, adjacency, hf_file

RES, MODELS = ROOT / "results" / "event_impact", OUT / "models"
VAL_START, TEST_START = pd.Timestamp("2024-01-01"), pd.Timestamp("2025-01-01")
MIN_CTRL, MIN_TRIPS = 2, 20
OFFSETS = list(range(-PRE_H, POST_H))
SESSION_FEATS = ["venue", "league", "is_concert", "dow", "start_hour", "duration_h", "n_events", "exp_att"]
CATS = ["venue", "league"]
VENUE_ALIASES = {"Aragon Ballroom": "Byline Bank Aragon Ballroom", "Guaranteed Rate Field": "Rate Field"}
PARAMS = dict(objective="regression", learning_rate=0.05, num_leaves=31, min_data_in_leaf=40,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
              cat_smooth=10, seed=42, deterministic=True, force_row_wise=True, verbose=-1)
TARGETS = {  # name -> (label, unit, cities)
    "extra_pickups": ("extra pickups per hour", "trips", ("nyc", "chicago")),
    "extra_dropoffs": ("extra dropoffs per hour at the venue", "trips", ("nyc", "chicago")),
    "speed_pct": ("local trip speed change", "%", ("nyc", "chicago")),
    "wait_delta_s": ("rider wait change", "s", ("nyc",)),
    "fare_pct": ("fare per mile change", "%", ("nyc", "chicago")),
    "pay_pct": ("driver pay per trip-hour change", "%", ("nyc",)),
}


# ---------------------------------------------------------------- data
def load_sessions(city):
    s = pd.read_parquet(OUT / f"{city}_sessions.parquet")
    s["venue"] = s.venue.replace(VENUE_ALIASES)
    s = s[s.n_ctrl >= MIN_CTRL].copy()
    s["split"] = np.where(s.start < VAL_START, "train", np.where(s.start < TEST_START, "valid", "test"))
    s["is_concert"] = (s.category == "concerts").astype(int)
    s["dow"] = s.start.dt.dayofweek
    s["start_hour"] = s.start.dt.hour + s.start.dt.minute / 60
    s["duration_h"] = (s.end - s.start).dt.total_seconds() / 3600
    att = s[s.split == "train"].groupby(["venue", "league"]).attendance.mean().rename("exp_att")
    s = s.merge(att, on=["venue", "league"], how="left")  # typical attendance, training years only
    return s


def as_cats(df, levels):
    for c, lv in levels.items():
        df[c] = pd.Categorical(df[c], categories=lv)
    return df


def zone_table(city):
    z = pd.read_parquet(hf_file(f"zones_{city}.parquet"), columns=["zone", "zone_name", "centroid_lat", "centroid_lon"])
    return z.set_index("zone")


def km(z, a, b):
    la, lb = np.radians(z.centroid_lat.reindex(a).to_numpy()), np.radians(z.centroid_lat.reindex(b).to_numpy())
    dlon = np.radians(z.centroid_lon.reindex(b).to_numpy() - z.centroid_lon.reindex(a).to_numpy())
    h = np.sin((lb - la) / 2) ** 2 + np.cos(la) * np.cos(lb) * np.sin(dlon / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(h))


def flow_rows(city, s, z):
    """Zero-filled (session, direction, remote zone) rows over each venue zone's candidate zones."""
    f = pd.read_parquet(OUT / f"{city}_flows.parquet").merge(s[["session_id", "zone", "split", "n_ctrl"]]
                                                           .rename(columns={"n_ctrl": "nc"}), on="session_id")
    f["event_n"], f["ctrl"] = f.event_n.fillna(0), f.ctrl_sum.fillna(0) / f.nc
    n_train = s[s.split == "train"].groupby("zone").size().rename("n_sess")
    tr = f[f.split == "train"].groupby(["zone", "direction", "remote_zone"])[["event_n", "ctrl"]].sum().reset_index()
    tr = tr.merge(n_train, on="zone")
    tr["pair_event"], tr["pair_base"] = tr.event_n / tr.n_sess, tr.ctrl / tr.n_sess
    cand = tr[(tr.pair_event >= 0.3) | (tr.pair_base >= 0.3)][["zone", "direction", "remote_zone", "pair_base"]]
    grid = s[["session_id", "zone"]].merge(cand, on="zone")
    d = grid.merge(f[["session_id", "direction", "remote_zone", "event_n", "ctrl"]],
                   on=["session_id", "direction", "remote_zone"], how="left").fillna({"event_n": 0, "ctrl": 0})
    d["extra"] = d.event_n - d.ctrl
    d["is_departure"] = (d.direction == "departure").astype(int)
    d["dist_km"] = km(z, d.zone.to_numpy(), d.remote_zone.to_numpy())
    covered = d.groupby("session_id").event_n.sum().sum() / f[f.session_id.isin(s.session_id)].event_n.sum()
    return d.merge(s[["session_id", "split", *SESSION_FEATS]], on="session_id"), cand, covered


def profile_rows(city, s, ring):
    p = pd.read_parquet(OUT / f"{city}_profile.parquet")
    grid = (s[["session_id", "zone"]].merge(ring, on="zone")
            .merge(pd.DataFrame({"off": OFFSETS}), how="cross"))
    d = grid.merge(p, on=["session_id", "ring_zone", "off"], how="left")
    nc = d.session_id.map(s.set_index("session_id").n_ctrl)
    num = [c for c in p.columns if c[:2] in ("e_", "c_")]
    d[num] = d[num].fillna(0)
    ok = (d.e_n >= MIN_TRIPS) & (d.c_n / nc >= MIN_TRIPS)
    ratio = lambda a, b, c, e: np.where(ok & (d[b] > 0) & (d[e] > 0) & (d[c] > 0),
                                        (d[a] / d[b].where(d[b] > 0)) / (d[c] / d[e].where(d[e] > 0)).where(d[c] > 0) - 1, np.nan)
    d["extra_pickups"] = d.e_n - d.c_n / nc
    d["speed_pct"] = np.clip(100 * ratio("e_s_miles", "e_s_secs", "c_s_miles", "c_s_secs"), -60, 100)
    d["fare_pct"] = np.clip(100 * ratio("e_fare", "e_miles", "c_fare", "c_miles"), -60, 200)
    d["pay_pct"] = np.clip(100 * ratio("e_pay", "e_secs", "c_pay", "c_secs"), -60, 200)
    wok = ok & (d.e_wait_n >= MIN_TRIPS) & (d.c_wait_n / nc >= MIN_TRIPS)
    d["wait_delta_s"] = np.where(wok, d.e_wait_sum / d.e_wait_n.where(wok) - d.c_wait_sum / d.c_wait_n.where(wok), np.nan)
    d["is_venue"] = (d.ring_zone == d.zone).astype(int)
    dr = pd.read_parquet(OUT / f"{city}_dropoffs.parquet")
    dr["extra_dropoffs"] = dr.e_n.fillna(0) - dr.c_n.fillna(0) / dr.n_ctrl
    d = d.merge(dr[["session_id", "off", "extra_dropoffs"]], on=["session_id", "off"], how="left")
    d["extra_dropoffs"] = np.where(d.is_venue == 1, d.extra_dropoffs.fillna(0), np.nan)
    d = d.merge(s[["session_id", "split", *SESSION_FEATS]], on="session_id")
    d["clock_hour"] = (d.start_hour + d.off) % 24
    keep = ["session_id", "zone", "ring_zone", "off", "is_venue", "clock_hour", "split", *SESSION_FEATS, *TARGETS]
    return d[keep]


# ---------------------------------------------------------------- models
def fit(train, valid, feats, target, cats, weight=None):
    tr, va = train[train[target].notna()], valid[valid[target].notna()]
    dtr = lgb.Dataset(tr[feats], tr[target], categorical_feature=cats, free_raw_data=False)
    dva = lgb.Dataset(va[feats], va[target], reference=dtr)
    return lgb.train(PARAMS, dtr, 3000, valid_sets=[dva],
                     callbacks=[lgb.early_stopping(100, verbose=False)])


def history_baseline(train, df, target, keys_full, keys_fallback):
    """Training mean for the most specific key that exists, else the fallback key, else 0."""
    tr = train[train[target].notna()]
    full = tr.groupby(keys_full, observed=True)[target].mean().rename("b_full").reset_index()
    fall = tr.groupby(keys_fallback, observed=True)[target].mean().rename("b_fall").reset_index()
    out = df[list(dict.fromkeys(keys_full + keys_fallback))].merge(full, on=keys_full, how="left")
    out = out.merge(fall, on=keys_fallback, how="left")
    return out.b_full.fillna(out.b_fall).fillna(0).to_numpy()


def boot_rows(test, target, n_boot=1000, seed=42):
    """MAE of model / venue-history / zero with paired session-bootstrap intervals."""
    t = test[test[target].notna()]
    if t.empty:
        return []
    g = t.assign(a_model=(t[target] - t["pred"]).abs(), a_hist=(t[target] - t["hist"]).abs(), a_zero=t[target].abs())
    per = g.groupby("session_id")[["a_model", "a_hist", "a_zero"]].sum().join(g.groupby("session_id").size().rename("n"))
    idx = np.random.default_rng(seed).integers(0, len(per), size=(n_boot, len(per)))
    arr, n = per[["a_model", "a_hist", "a_zero"]].to_numpy(), per["n"].to_numpy()
    b = arr[idx].sum(axis=1) / n[idx].sum(axis=1)[:, None]
    pt = arr.sum(axis=0) / n.sum()
    rows = [dict(metric=f"MAE {name}", estimate=pt[i], ci_low=np.percentile(b[:, i], 2.5),
                 ci_high=np.percentile(b[:, i], 97.5)) for i, name in enumerate(("model", "venue history", "no effect"))]
    for i, name in ((1, "venue history"), (2, "no effect")):
        gap = b[:, 0] - b[:, i]
        rows.append(dict(metric=f"MAE model minus {name}", estimate=pt[0] - pt[i],
                         ci_low=np.percentile(gap, 2.5), ci_high=np.percentile(gap, 97.5)))
    return [dict(r, n_rows=len(t), n_sessions=len(per)) for r in rows]


def top_capture(test, k=10, min_extra=50):
    """Share of a session's positive extra trips that fall in the predicted top-k zones."""
    rows = []
    for (sid, direction), g in test.groupby(["session_id", "direction"]):
        pos = g.extra.clip(lower=0)
        if pos.sum() < min_extra:
            continue
        cap = lambda col: pos[g[col].nlargest(k).index].sum() / pos.sum()
        rows.append(dict(session_id=sid, direction=direction, model=cap("pred"), hist=cap("hist"),
                         oracle=pos.nlargest(k).sum() / pos.sum()))
    return pd.DataFrame(rows)


def run(city):
    s, z = load_sessions(city), zone_table(city)
    adj = adjacency(city)
    venues = pd.DataFrame({"zone": sorted(s.zone.unique())})
    ring = pd.concat([venues.assign(ring_zone=venues.zone),
                      venues.merge(adj, on="zone").rename(columns={"neighbor": "ring_zone"})], ignore_index=True)
    levels = {c: sorted(s[s.split == "train"][c].unique()) for c in CATS}
    print(f"\n=== {city}: sessions train/valid/test = "
          f"{', '.join(str((s.split == k).sum()) for k in ('train', 'valid', 'test'))}", flush=True)
    metrics, boosters = [], {}

    # flows
    fl, cand, covered = flow_rows(city, s, z)
    fl = as_cats(fl, levels)
    fl["remote_zone_c"] = pd.Categorical(fl.remote_zone, categories=sorted(cand.remote_zone.unique()))
    fl["zone_c"] = pd.Categorical(fl.zone, categories=sorted(venues.zone))
    f_feats = SESSION_FEATS + ["zone_c", "remote_zone_c", "is_departure", "dist_km", "pair_base"]
    tr, va, te = (fl[fl.split == k] for k in ("train", "valid", "test"))
    boosters["flow"] = fit(tr, va, f_feats, "extra", CATS + ["zone_c", "remote_zone_c"])
    fl["pred"] = boosters["flow"].predict(fl[f_feats], num_iteration=boosters["flow"].best_iteration)
    fl["hist"] = history_baseline(tr, fl, "extra", ["venue", "league", "direction", "remote_zone"],
                                  ["zone", "direction", "remote_zone"])
    te = fl[fl.split == "test"]
    for direction in ("arrival", "departure"):
        d = te[te.direction == direction]
        metrics += [dict(target=f"flow extra trips ({direction}), per zone pair", **r) for r in boot_rows(d, "extra")]
        tot = d.groupby("session_id")[["extra", "pred", "hist"]].sum().reset_index()
        metrics += [dict(target=f"flow extra trips ({direction}), session total", **r) for r in boot_rows(tot, "extra")]
    cap = top_capture(te)
    for direction, g in cap.groupby("direction"):
        for col in ("model", "hist", "oracle"):
            metrics.append(dict(target=f"flow top-10 zones' share of extra trips ({direction})",
                                metric={"model": "model", "hist": "venue history", "oracle": "best possible"}[col],
                                estimate=g[col].mean(), n_sessions=len(g)))
    print(f"flow model: {boosters['flow'].best_iteration} trees; candidate zones cover {covered:.1%} of event-window trips; "
          f"{len(tr):,} train rows", flush=True)

    # profiles
    pr = as_cats(profile_rows(city, s, ring), levels)
    pr["ring_zone_c"] = pd.Categorical(pr.ring_zone, categories=sorted(ring.ring_zone.unique()))
    p_feats = SESSION_FEATS + ["ring_zone_c", "is_venue", "off", "clock_hour"]
    tr, va = pr[pr.split == "train"], pr[pr.split == "valid"]
    for target, (label, unit, cities) in TARGETS.items():
        if city not in cities:
            continue
        boosters[target] = fit(tr, va, p_feats, target, CATS + ["ring_zone_c"])
        pr[f"pred_{target}"] = boosters[target].predict(pr[p_feats], num_iteration=boosters[target].best_iteration)
        pr[f"hist_{target}"] = history_baseline(tr, pr, target, ["venue", "league", "ring_zone", "off"],
                                                ["zone", "ring_zone", "off"])
        te = pr[pr.split == "test"].rename(columns={f"pred_{target}": "pred", f"hist_{target}": "hist"})
        for scope, d in (("venue zone", te[te.is_venue == 1]), ("adjacent zones", te[te.is_venue == 0])):
            if target == "extra_dropoffs" and scope != "venue zone":
                continue
            metrics += [dict(target=f"{label} ({unit}), {scope}", **r) for r in boot_rows(d, target)]
        print(f"{target}: {boosters[target].best_iteration} trees", flush=True)

    RES.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    for name, b in boosters.items():
        b.save_model(str(MODELS / f"{city}_{name}.txt"), num_iteration=b.best_iteration)
    m = pd.DataFrame(metrics)
    m.insert(0, "city", city)
    m.to_csv(RES / f"{city}_metrics.csv", index=False)
    show = m[m.metric.str.startswith("MAE")].pivot_table(index="target", columns="metric", values="estimate", sort=False)
    gap = m[m.metric == "MAE model minus venue history"].set_index("target")
    show["gap CI"] = [f"{gap.loc[t, 'ci_low']:+.3f} to {gap.loc[t, 'ci_high']:+.3f}" for t in show.index]
    print(show.round(3).to_string())
    print(m[~m.metric.str.startswith("MAE")][["target", "metric", "estimate", "n_sessions"]].round(3).to_string(index=False))

    # per venue/league summary on test (what the profile looks like, measured vs predicted)
    v = pr[(pr.split == "test") & (pr.is_venue == 1)]
    cols = [c for t in TARGETS if city in TARGETS[t][2] for c in (t, f"pred_{t}")]
    by = v.groupby(["venue", "league", "off"], observed=True)[cols].mean().join(
        v.groupby(["venue", "league", "off"], observed=True).session_id.nunique().rename("n_sessions")).reset_index()
    by[by.n_sessions >= 5].round(2).to_csv(RES / f"{city}_by_venue.csv", index=False)

    with open(OUT / f"{city}_predictions.pkl", "wb") as fh:
        pickle.dump(dict(sessions=s, flows=fl, profile=pr, ring=ring, cand=cand, levels=levels,
                         f_feats=f_feats, p_feats=p_feats, zones=z), fh)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--city", nargs="+", default=["nyc", "chicago"])
    for city in ap.parse_args().city:
        run(city)


if __name__ == "__main__":
    main()
