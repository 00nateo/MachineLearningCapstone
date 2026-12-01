#!/usr/bin/env python
"""Build the small, committed inputs for scripts/make_figures.py.

Writes results/figures/inputs/:
  hotspot_monthly.csv   monthly top-decile F1 per model, 2024 (calibrate) + test, from the
                        same score_test.py code path (run --split calibrate and --split test first)
  zone_rates.csv        per zone over the test period: share of hours that are hotspots,
                        surge-eligible, and surges (surge_150)
  nyc_zones.geojson     NYC taxi zones from the HF dataset, simplified, in EPSG:2263 (feet)
  zone_stats.json       concentration numbers quoted in the map caption

Needs duckdb + geopandas (the .venv-torch environment). Plotting needs only matplotlib.
Usage: python scripts/figure_data.py
"""
import glob
import json
from pathlib import Path

import duckdb
import geopandas as gpd
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC_ML, OUT = ROOT / "data" / "processed_ml", ROOT / "results" / "figures" / "inputs"
HF_ZONES = "~/.cache/huggingface/hub/datasets--MLCapstoneRideshare--rideshare-hotspots/snapshots/*/zones_nyc.parquet"
VOLUME_FLOOR = 10


def monthly():
    check = ROOT / "data" / "results" / "check_calibrate"
    cal = pd.read_csv(check / "nyc_fold3_calibrate_hotspot_monthly.csv")
    test = pd.read_csv(ROOT / "results" / "test" / "nyc_fold3_test_hotspot_monthly.csv")
    out = pd.concat([cal.assign(split="calibrate"), test.assign(split="test")], ignore_index=True)
    out.to_csv(OUT / "hotspot_monthly.csv", index=False)
    pd.read_csv(check / "nyc_fold3_calibrate_hotspot_ci.csv").to_csv(OUT / "hotspot_ci_2024.csv", index=False)


def conformal_counts(con):
    """True-hotspot counts behind the hotspot-only coverage rows of figure 3."""
    df = con.execute("""
        SELECT CASE WHEN split = 'test' THEN 'test' ELSE '2024H2 reference' END AS period,
               sum(hotspot::INT) AS hotspots_all,
               sum((hotspot AND nws_warning_flag)::INT) AS hotspots_nws_warning
        FROM read_parquet(?) WHERE split = 'test' OR (split = 'calibrate' AND hour >= TIMESTAMP '2024-07-01')
        GROUP BY 1""", [str(PROC_ML / "nyc_fold3_pred.parquet")]).df()
    (OUT / "conformal_counts.json").write_text(json.dumps(df.set_index("period").to_dict("index"), indent=2) + "\n")


def zone_rates(con):
    rates = con.execute(f"""
        SELECT f.zone, count(*) AS hours,
               avg(f.hotspot::DOUBLE) AS hotspot_share,
               avg((s.baseline >= {VOLUME_FLOOR})::DOUBLE) AS eligible_share,
               avg(CASE WHEN s.baseline >= {VOLUME_FLOOR} THEN s.surge_150::DOUBLE ELSE 0 END) AS surge_share,
               sum(f.hotspot::INT) AS hotspot_hours,
               sum(CASE WHEN s.baseline >= {VOLUME_FLOOR} THEN s.surge_150::INT ELSE 0 END) AS surge_hours,
               sum(CASE WHEN s.baseline >= {VOLUME_FLOOR} AND s.surge_150 AND f.hotspot THEN 1 ELSE 0 END) AS surge_and_hotspot_hours
        FROM read_parquet(?) f JOIN read_parquet(?) s USING (zone, hour)
        WHERE f.fold3 = 'test' GROUP BY f.zone ORDER BY f.zone
    """, [str(PROC_ML / "nyc_features.parquet"), str(PROC_ML / "nyc_surge.parquet")]).df()
    rates.to_csv(OUT / "zone_rates.csv", index=False)
    top = rates.sort_values("hotspot_hours", ascending=False)
    stats = dict(period="2025-01-01 to 2026-08-31 (fold 3 test)", zones=len(rates),
                 top20_share_of_hotspot_hours=float(top["hotspot_hours"].head(20).sum() / top["hotspot_hours"].sum()),
                 zones_ever_surge_eligible=int((rates["eligible_share"] > 0).sum()),
                 share_of_surge_hours_that_are_hotspots=float(rates["surge_and_hotspot_hours"].sum() / rates["surge_hours"].sum()))
    (OUT / "zone_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


def zones():
    path = glob.glob(str(Path(HF_ZONES).expanduser()))[0]
    g = gpd.read_parquet(path)[["zone", "borough", "zone_name", "geometry"]].to_crs(2263)
    g["geometry"] = g.geometry.simplify(150, preserve_topology=True)  # 150 ft: invisible at page size
    g.to_file(OUT / "nyc_zones.geojson", driver="GeoJSON")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    monthly()
    with duckdb.connect() as con:
        zone_rates(con)
        conformal_counts(con)
    zones()
    for f in sorted(OUT.iterdir()):
        print(f"{f.stat().st_size / 1024:8.1f} KB  {f.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
