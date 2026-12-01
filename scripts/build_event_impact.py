#!/usr/bin/env python
"""Per-event impact measurements from raw trips: event night vs the same hours on normal weeks.

Unit: a venue *session* = overlapping/adjacent scheduled events in one venue zone, merged
(US Open match lists become one session per day). For every session and for the same
clock window shifted by -4..+4 weeks ("control weeks"), this counts, from trip records:

  flows     arrivals  : trips dropped off in the venue zone from 2 h before to 30 min after
                        the start, by pickup zone ("where riders come from")
            departures: trips picked up in the venue zone from 1 h before to 2 h after the
                        estimated end, by dropoff zone ("where riders go")
  profile   pickups in the venue zone and each adjacent zone, per hour from 3 h before to
            6 h after the start: count, miles, seconds (-> speed), rider wait (request to
            pickup; NYC only), fare, driver pay (NYC only). s_miles / s_secs cover trips
            of 3 miles or less: their speed is the local-traffic measure, because long
            post-event rides home use highways and hide street congestion
  dropoffs  dropoffs in the venue zone per hour (the arrival wave)

Control weeks that contain another session in the venue zone or an adjacent zone are
dropped, as are weeks outside the trip data. "Extra" = event value minus the mean of the
remaining control weeks. These are event-associated differences, not proven causal effects,
and only completed trips are observed.

Outputs (data/event_impact/): {city}_sessions.parquet, {city}_flows.parquet,
{city}_profile.parquet, {city}_dropoffs.parquet. Raw trip files are read only.

Usage: python scripts/build_event_impact.py --city nyc chicago [--workers 6] [--months 2024-01 ...]
"""
import argparse
import glob
import re
import time
from multiprocessing import Pool
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC_ML, TRIPS, OUT = ROOT / "data" / "processed_ml", ROOT / "data" / "trips", ROOT / "data" / "event_impact"
HF = Path("~/.cache/huggingface/hub/datasets--MLCapstoneRideshare--rideshare-hotspots/snapshots").expanduser()
SHIFTS = [w * 7 for w in range(-4, 5)]           # days; 0 = the event itself
PRE_H, POST_H = 3, 6                             # hourly profile window around the start
MERGE_GAP = pd.Timedelta(minutes=60)
COVID = (pd.Timestamp("2020-03-01"), pd.Timestamp("2021-07-01"))
CITY = {
    "nyc": dict(glob="nyc_fhvhv/*.parquet", select="""
        PULocationID::INT AS pu, DOLocationID::INT AS d_o, pickup_datetime AS pickup,
        dropoff_datetime AS dropoff, trip_miles AS miles, trip_time::DOUBLE AS secs,
        CASE WHEN request_datetime IS NOT NULL AND pickup_datetime >= request_datetime
                  AND pickup_datetime - request_datetime <= INTERVAL 1 HOUR
             THEN epoch(pickup_datetime - request_datetime) END AS wait_s,
        base_passenger_fare AS fare, driver_pay AS pay"""),
    "chicago": dict(glob="chicago_trips/*/*.parquet", select="""
        pickup_community_area::INT AS pu, dropoff_community_area::INT AS d_o,
        trip_start_timestamp AS pickup, trip_end_timestamp AS dropoff, trip_miles AS miles,
        trip_seconds::DOUBLE AS secs, NULL::DOUBLE AS wait_s, fare, NULL::DOUBLE AS pay"""),
}


def hf_file(name):
    return glob.glob(str(HF / "*" / name))[0]


def adjacency(city):
    a = pd.read_parquet(hf_file("zone_adjacency.parquet"))
    return a[a.city == city][["zone", "neighbor"]]


def month_files(city):
    files = {}
    for f in sorted(glob.glob(str(TRIPS / CITY[city]["glob"]))):
        files[re.search(r"(\d{4}-\d{2})", Path(f).name).group(1)] = f
    return files


def build_sessions(city, first, last):
    """Merge events per venue zone into sessions; label each by its largest event."""
    ev = pd.read_parquet(PROC_ML / f"{city}_event_catalog.parquet")
    ev = ev[ev.zone.notna() & ev.category.isin(["sports", "concerts"])].copy()
    ev["zone"] = ev.zone.astype(int)
    ev["att"] = ev.attendance.fillna(0)
    rows = []
    for zone, g in ev.sort_values("start_local").groupby("zone"):
        cur = None
        for e in g.itertuples(index=False):
            if cur is not None and e.start_local <= cur["end"] + MERGE_GAP:
                cur["end"] = max(cur["end"], e.end_local_est)
                cur["events"].append(e)
            else:
                if cur is not None:
                    rows.append(cur)
                cur = dict(zone=zone, start=e.start_local, end=e.end_local_est, events=[e])
        rows.append(cur)
    out = []
    for r in rows:
        main = max(r["events"], key=lambda e: e.att)
        out.append(dict(zone=r["zone"], start=r["start"], end=r["end"], n_events=len(r["events"]),
                        venue=main.venue_name, league=main.league, category=main.category,
                        title=main.title, attendance=main.att if main.att > 0 else np.nan))
    s = pd.DataFrame(out)
    s = s[(s.start >= first + pd.Timedelta(days=1)) & (s.start <= last - pd.Timedelta(days=1))]
    s = s[~((s.start >= COVID[0]) & (s.start < COVID[1]))].sort_values("start").reset_index(drop=True)
    s.insert(0, "session_id", np.arange(len(s)))
    return s


def windows(sessions, ring):
    """One row per session x shift, flagged valid unless another session sits in the ring."""
    frames = []
    for k in SHIFTS:
        d = sessions[["session_id", "zone", "start", "end"]].copy()
        d["shift"] = k
        d["t0"] = d.start + pd.Timedelta(days=k)
        d["t1"] = d.end + pd.Timedelta(days=k)
        frames.append(d.drop(columns=["start", "end"]))
    w = pd.concat(frames, ignore_index=True)
    w["w_lo"], w["w_hi"] = w.t0 - pd.Timedelta(hours=PRE_H), w.t0 + pd.Timedelta(hours=POST_H)
    w["arr_lo"], w["arr_hi"] = w.t0 - pd.Timedelta(hours=2), w.t0 + pd.Timedelta(minutes=30)
    w["dep_lo"], w["dep_hi"] = w.t1 - pd.Timedelta(hours=1), w.t1 + pd.Timedelta(hours=2)
    w["lo"], w["hi"] = w[["w_lo", "arr_lo"]].min(axis=1), w[["w_hi", "dep_hi"]].max(axis=1)
    with duckdb.connect() as con:
        con.register("w", w)
        con.register("s", sessions[["session_id", "zone", "start", "end"]])
        con.register("ring", ring)
        bad = con.execute("""
            SELECT DISTINCT w.session_id, w.shift FROM w JOIN ring r ON r.zone = w.zone
            JOIN s ON s.zone = r.ring_zone AND s.start < w.hi AND s."end" > w.lo
            WHERE w.shift <> 0""").df()
    w = w.merge(bad.assign(contaminated=True), on=["session_id", "shift"], how="left")
    w["contaminated"] = w.contaminated.fillna(False).astype(bool)
    return w


def process_month(args):
    city, month, path, out_dir = args
    w = pd.read_parquet(out_dir / "_windows.parquet")
    ring = pd.read_parquet(out_dir / "_ring.parquet")
    lo, hi = pd.Timestamp(month + "-01") - pd.Timedelta(days=2), pd.Timestamp(month + "-01") + pd.Timedelta(days=34)
    w = w[(w.hi >= lo) & (w.lo <= hi) & ~w.contaminated]
    con = duckdb.connect(config=dict(threads=2, memory_limit="6GB", temp_directory=str(ROOT / "data" / "duckdb_tmp")))
    con.execute("SET enable_progress_bar = false")
    con.register("w", w)
    con.register("ring", ring)
    con.execute(f"""
        CREATE TEMP TABLE t AS SELECT * FROM (SELECT {CITY[city]['select']} FROM read_parquet('{path}'))
        WHERE secs BETWEEN 60 AND 10800 AND miles BETWEEN 0.1 AND 100 AND pu IS NOT NULL AND d_o IS NOT NULL
          AND (pu IN (SELECT ring_zone FROM ring) OR d_o IN (SELECT zone FROM ring))""")
    con.execute("CREATE TEMP TABLE wr AS SELECT w.session_id, w.shift, r.ring_zone, w.t0, w.w_lo, w.w_hi "
                "FROM w JOIN ring r USING (zone)")
    out = {}
    out["profile"] = con.execute("""
        SELECT wr.session_id, wr.shift, wr.ring_zone, floor(epoch(t.pickup - wr.t0) / 3600)::INT AS off,
               count(*) AS n, sum(miles) AS miles, sum(secs) AS secs, sum(wait_s) AS wait_sum,
               count(wait_s) AS wait_n, sum(fare) AS fare, sum(pay) AS pay,
               sum(miles) FILTER (WHERE miles <= 3) AS s_miles, sum(secs) FILTER (WHERE miles <= 3) AS s_secs
        FROM t JOIN wr ON t.pu = wr.ring_zone AND t.pickup >= wr.w_lo AND t.pickup < wr.w_hi
        GROUP BY ALL""").df()
    out["dropoffs"] = con.execute("""
        SELECT w.session_id, w.shift, floor(epoch(t.dropoff - w.t0) / 3600)::INT AS off, count(*) AS n
        FROM t JOIN w ON t.d_o = w.zone AND t.dropoff >= w.w_lo AND t.dropoff < w.w_hi GROUP BY ALL""").df()
    out["flows"] = con.execute("""
        SELECT w.session_id, w.shift, 'arrival' AS direction, t.pu AS remote_zone, count(*) AS n
        FROM t JOIN w ON t.d_o = w.zone AND t.dropoff >= w.arr_lo AND t.dropoff < w.arr_hi
        WHERE t.pu <> w.zone GROUP BY ALL
        UNION ALL
        SELECT w.session_id, w.shift, 'departure', t.d_o, count(*)
        FROM t JOIN w ON t.pu = w.zone AND t.pickup >= w.dep_lo AND t.pickup < w.dep_hi
        WHERE t.d_o <> w.zone GROUP BY ALL""").df()
    con.close()
    for name, df in out.items():
        df.to_parquet(out_dir / "shards" / f"{name}-{month}.parquet", index=False)
    return month, {k: len(v) for k, v in out.items()}


def combine(city, out_dir, w, sessions, work):
    """Sum shards across months, then split into event (shift 0) and control-week totals."""
    valid = w[~w.contaminated & w.in_data][["session_id", "shift"]]
    n_ctrl = valid[valid["shift"] != 0].groupby("session_id").size().rename("n_ctrl")
    sessions = sessions.merge(n_ctrl, on="session_id", how="left").fillna({"n_ctrl": 0})
    sessions["n_ctrl"] = sessions.n_ctrl.astype(int)
    sessions.to_parquet(out_dir / f"{city}_sessions.parquet", index=False)
    con = duckdb.connect()
    con.execute("SET enable_progress_bar = false")
    con.register("valid", valid)
    con.register("nc", sessions[["session_id", "n_ctrl"]])
    shard = lambda name: f"read_parquet('{work}/shards/{name}-*.parquet')"
    con.execute(f"""COPY (
        SELECT session_id, direction, remote_zone,
               sum(n) FILTER (WHERE shift = 0)::DOUBLE AS event_n,
               sum(n) FILTER (WHERE shift <> 0)::DOUBLE AS ctrl_sum, any_value(n_ctrl) AS n_ctrl
        FROM {shard('flows')} JOIN valid USING (session_id, shift) JOIN nc USING (session_id)
        GROUP BY ALL) TO '{out_dir}/{city}_flows.parquet' (FORMAT parquet, COMPRESSION zstd)""")
    sums = ", ".join(f"sum({c}) FILTER (WHERE shift = 0) AS e_{c}, sum({c}) FILTER (WHERE shift <> 0) AS c_{c}"
                     for c in ("n", "miles", "secs", "wait_sum", "wait_n", "fare", "pay", "s_miles", "s_secs"))
    con.execute(f"""COPY (
        SELECT session_id, ring_zone, off, {sums}, any_value(n_ctrl) AS n_ctrl
        FROM {shard('profile')} JOIN valid USING (session_id, shift) JOIN nc USING (session_id)
        GROUP BY ALL) TO '{out_dir}/{city}_profile.parquet' (FORMAT parquet, COMPRESSION zstd)""")
    con.execute(f"""COPY (
        SELECT session_id, off, sum(n) FILTER (WHERE shift = 0)::DOUBLE AS e_n,
               sum(n) FILTER (WHERE shift <> 0)::DOUBLE AS c_n, any_value(n_ctrl) AS n_ctrl
        FROM {shard('dropoffs')} JOIN valid USING (session_id, shift) JOIN nc USING (session_id)
        GROUP BY ALL) TO '{out_dir}/{city}_dropoffs.parquet' (FORMAT parquet, COMPRESSION zstd)""")
    for name in ("sessions", "flows", "profile", "dropoffs"):
        n = con.execute(f"SELECT count(*) FROM read_parquet('{out_dir}/{city}_{name}.parquet')").fetchone()[0]
        print(f"  {city}_{name}.parquet: {n:,} rows")
    print(f"  sessions with >= 2 clean control weeks: {(sessions.n_ctrl >= 2).sum():,} of {len(sessions):,}")


def run(city, workers, months):
    files = month_files(city)
    first = pd.Timestamp(min(files) + "-01")
    last = pd.Timestamp(max(files) + "-01") + pd.offsets.MonthBegin(1)
    out_dir = OUT / f"_{city}_work"
    (out_dir / "shards").mkdir(parents=True, exist_ok=True)
    sessions = build_sessions(city, first, last)
    adj = adjacency(city)
    venues = pd.DataFrame({"zone": sorted(sessions.zone.unique())})
    ring = pd.concat([venues.assign(ring_zone=venues.zone),
                      venues.merge(adj, on="zone").rename(columns={"neighbor": "ring_zone"})], ignore_index=True)
    w = windows(sessions, ring)
    w["in_data"] = (w.lo >= first) & (w.hi <= last) & ~((w.hi > COVID[0]) & (w.lo < COVID[1]))
    w.loc[w["shift"] == 0, "in_data"] = True
    w.to_parquet(out_dir / "_windows.parquet", index=False)
    ring.to_parquet(out_dir / "_ring.parquet", index=False)
    todo = [(city, m, f, out_dir) for m, f in files.items() if (not months or m in months)
            and not (out_dir / "shards" / f"flows-{m}.parquet").exists()]  # finished months are reused
    print(f"{city}: {len(sessions):,} sessions in {len(venues)} venue zones ({len(ring)} ring rows), "
          f"{len(todo)} month files, {workers} workers", flush=True)
    t0 = time.time()
    with Pool(workers) as pool:
        for i, (month, sizes) in enumerate(pool.imap_unordered(process_month, todo), 1):
            if i % 10 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} months ({time.time() - t0:.0f}s) last {month} {sizes}", flush=True)
    if not months:
        combine(city, OUT, w, sessions, out_dir)
    return out_dir


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--city", nargs="+", default=["nyc", "chicago"], choices=list(CITY))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--months", nargs="*", default=[], help="only these YYYY-MM files (timing test; no combine)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for city in a.city:
        run(city, a.workers, a.months)


if __name__ == "__main__":
    main()
