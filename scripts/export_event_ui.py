#!/usr/bin/env python
"""Export the event-impact models to one self-contained HTML demo (both cities).

Reads data/event_impact/{city}_predictions.pkl and the saved LightGBM models, then writes
results/event_impact/event_impact_demo.html from scripts/event_ui_template.html with:
  - simplified zone shapes as SVG paths
  - "new event" predictions on a grid of venue x event type x weekday x start time
    (the page looks them up; the models themselves are not run in the browser)
  - held-out 2025-26 sessions with predicted and measured values side by side
  - the test metrics from results/event_impact/{city}_metrics.csv

Usage: python scripts/export_event_ui.py
"""
import json
import pickle
from itertools import product

import geopandas as gpd
import lightgbm as lgb
import numpy as np
import pandas as pd

from build_event_impact import OUT, ROOT, hf_file
from train_event_impact import MODELS, OFFSETS, RES, SESSION_FEATS, TARGETS

HOURS = [12, 13, 14, 15, 16, 17, 18, 19, 19.5, 20, 21]
LABELS = {"nyc": "New York City", "chicago": "Chicago"}
LEAGUES = {"concert": "Concert", "nba": "NBA basketball", "nhl": "NHL hockey", "mlb": "MLB baseball",
           "mls": "MLS soccer", "nfl": "NFL football", "wnba": "WNBA basketball", "ncaam": "College basketball (men)",
           "ncaaw": "College basketball (women)", "ncaaf-fbs": "College football", "ncaaf-fcs": "College football (FCS)",
           "us-open": "US Open tennis (day session)"}
CRS = {"nyc": 2263, "chicago": 26971}
MIN_TRAIN = 25


def shapes(city):
    g = gpd.read_parquet(hf_file(f"zones_{city}.parquet")).to_crs(CRS[city])
    if city == "nyc":
        g = g[g.zone != 1]  # Newark Airport sits far outside the city frame
    tol = 120 if city == "nyc" else 40
    g["geometry"] = g.geometry.simplify(tol, preserve_topology=True)
    x0, y0, x1, y1 = g.total_bounds
    scale = 1000 / (x1 - x0)
    height = round((y1 - y0) * scale)
    out = {}
    for r in g.itertuples():
        polys = r.geometry.geoms if r.geometry.geom_type == "MultiPolygon" else [r.geometry]
        d = "".join("M" + "L".join(f"{(x - x0) * scale:.0f},{(y1 - y) * scale:.0f}" for x, y in p.exterior.coords) + "Z"
                    for p in polys if p.area * scale * scale > 2)
        c = r.geometry.representative_point()
        out[int(r.zone)] = [r.zone_name, d, round((c.x - x0) * scale), round((y1 - c.y) * scale)]
    return out, height


def cats(df, like):
    for c in like.columns:
        if isinstance(like[c].dtype, pd.CategoricalDtype) and c in df:
            df[c] = pd.Categorical(df[c], categories=like[c].cat.categories)
    return df


def pack_flows(df, col):
    """{'a': [zone, trips, ...], 'd': [...]} keeping zones with at least 1 extra trip."""
    out = {}
    for direction, key in (("arrival", "a"), ("departure", "d")):
        g = df[(df.direction == direction) & (df[col] >= 1)].sort_values(col, ascending=False)
        out[key] = [int(v) for pair in zip(g.remote_zone, g[col].round()) for v in pair]
    return out


def pack_profile(df, targets, prefix):
    """Venue-zone rows: one list per target over OFFSETS. Ring: speed, wait/fare, pickups."""
    v = df[df.is_venue == 1].sort_values("off")
    rnd = lambda s, nd: [None if pd.isna(x) else (round(float(x), nd) if nd else int(round(x))) for x in s]
    out = {"p": {t: rnd(v[prefix + t], 0 if "extra" in t or t == "wait_delta_s" else 1) for t in targets}}
    second = "wait_delta_s" if "wait_delta_s" in targets else "fare_pct"
    out["r"] = {int(z): [rnd(g.sort_values("off")[prefix + "speed_pct"], 1),
                         rnd(g.sort_values("off")[prefix + second], 0 if second == "wait_delta_s" else 1)]
                for z, g in df[df.is_venue == 0].groupby("ring_zone")}
    return out


def export_city(city):
    with open(OUT / f"{city}_predictions.pkl", "rb") as fh:
        P = pickle.load(fh)
    s, fl, pr, ring, cand = P["sessions"], P["flows"], P["profile"], P["ring"], P["cand"]
    targets = [t for t in TARGETS if city in TARGETS[t][2]]
    boosters = {t: lgb.Booster(model_file=str(MODELS / f"{city}_{t}.txt")) for t in ["flow", *targets]}
    zones, height = shapes(city)
    zt = P["zones"]

    # ---- venue x league combos that the model has seen enough of
    tr = s[s.split == "train"]
    combos = (tr.groupby(["venue", "league"]).agg(n=("session_id", "size"), zone=("zone", "first"),
                                                  duration_h=("duration_h", "median"), n_events=("n_events", "median"),
                                                  exp_att=("exp_att", "first"), is_concert=("is_concert", "first"),
                                                  hour=("start_hour", "median"))
              .query(f"n >= {MIN_TRAIN}").reset_index())
    grid = combos.merge(pd.DataFrame(list(product(range(7), HOURS)), columns=["dow", "start_hour"]), how="cross")
    grid["gid"] = np.arange(len(grid))

    # ---- flows for the grid
    f = grid.merge(cand, on="zone")
    f["is_departure"] = (f.direction == "departure").astype(int)
    la, lb = np.radians(zt.centroid_lat.reindex(f.zone).to_numpy()), np.radians(zt.centroid_lat.reindex(f.remote_zone).to_numpy())
    dlon = np.radians(zt.centroid_lon.reindex(f.remote_zone).to_numpy() - zt.centroid_lon.reindex(f.zone).to_numpy())
    f["dist_km"] = 2 * 6371 * np.arcsin(np.sqrt(np.sin((lb - la) / 2) ** 2 + np.cos(la) * np.cos(lb) * np.sin(dlon / 2) ** 2))
    f["zone_c"], f["remote_zone_c"] = f.zone, f.remote_zone
    f = cats(f, fl)
    f["pred"] = boosters["flow"].predict(f[P["f_feats"]])

    # ---- profiles for the grid
    p = grid.merge(ring, on="zone").merge(pd.DataFrame({"off": OFFSETS}), how="cross")
    p["is_venue"] = (p.ring_zone == p.zone).astype(int)
    p["clock_hour"] = (p.start_hour + p.off) % 24
    p["ring_zone_c"] = p.ring_zone
    p = cats(p, pr)
    for t in targets:
        p["pred_" + t] = boosters[t].predict(p[P["p_feats"]])

    preds = {}
    fg, pg = dict(tuple(f.groupby("gid"))), dict(tuple(p.groupby("gid")))
    for r in grid.itertuples():
        key = f"{r.venue}|{r.league}|{r.dow}|{r.start_hour:g}"
        preds[key] = {**pack_flows(fg[r.gid], "pred"), **pack_profile(pg[r.gid], targets, "pred_")}

    venues = []
    for venue, g in combos.groupby("venue"):
        venues.append(dict(name=venue, zone=int(g.zone.iloc[0]),
                           leagues=[dict(id=r.league, label=LEAGUES.get(r.league, r.league), n=int(r.n),
                                         dur=round(float(r.duration_h), 1),
                                         hour=min(HOURS, key=lambda h: abs(h - r.hour)))
                                    for r in g.sort_values("n", ascending=False).itertuples()]))
    venues.sort(key=lambda v: -sum(l["n"] for l in v["leagues"]))

    # ---- held-out sessions: for each venue/league the best-attended one plus two picked at random
    te = s[(s.split == "test")].merge(combos[["venue", "league"]], on=["venue", "league"])
    size = fl[fl.split == "test"].groupby("session_id").event_n.sum().rename("size")
    te = te.merge(size, on="session_id")
    rng = np.random.default_rng(7)
    picks = []
    for _, g in te.groupby(["venue", "league"]):
        ids = [g.sort_values("size", ascending=False).session_id.iloc[0]]
        rest = g[~g.session_id.isin(ids)].session_id.to_numpy()
        ids += list(rng.choice(rest, size=min(2, len(rest)), replace=False))
        picks += ids
    held = []
    actual = {t: t for t in targets}
    for r in s[s.session_id.isin(picks)].sort_values("start").itertuples():
        ff, pp = fl[fl.session_id == r.session_id], pr[pr.session_id == r.session_id]
        item = dict(id=int(r.session_id), venue=r.venue, zone=int(r.zone), league=r.league,
                    title=str(r.title)[:60], start=r.start.strftime("%Y-%m-%d %H:%M"),
                    dow=int(r.dow), hour=round(float(r.start_hour), 2), dur=round(float(r.duration_h), 1),
                    pred={**pack_flows(ff, "pred"), **pack_profile(pp, targets, "pred_")},
                    act={**pack_flows(ff, "extra"), **pack_profile(pp, targets, "")})
        held.append(item)

    m = pd.read_csv(RES / f"{city}_metrics.csv")
    rows = []
    for target, g in m[m.metric.str.startswith("MAE")].groupby("target", sort=False):
        e = g.set_index("metric")
        gap = e.loc["MAE model minus venue history"]
        rows.append([target, round(e.loc["MAE model", "estimate"], 2), round(e.loc["MAE venue history", "estimate"], 2),
                     round(e.loc["MAE no effect", "estimate"], 2), round(gap.ci_low, 2), round(gap.ci_high, 2),
                     int(e.loc["MAE model", "n_sessions"])])
    return dict(label=LABELS[city], zones=zones, height=height, venues=venues, hours=HOURS, offsets=OFFSETS,
                targets=targets, preds=preds, held=held, metrics=rows,
                counts={k: int((s.split == k).sum()) for k in ("train", "valid", "test")})


def main():
    data = {city: export_city(city) for city in ("nyc", "chicago")}
    blob = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    html = (ROOT / "scripts" / "event_ui_template.html").read_text().replace("/*__DATA__*/null", blob)
    out = RES / "event_impact_demo.html"
    out.write_text(html)
    for city, d in data.items():
        print(f"{city}: {len(d['venues'])} venues, {len(d['preds']):,} grid predictions, {len(d['held'])} held-out sessions")
    print(f"-> {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
