# Event impact profile (NYC and Chicago)

A second model alongside the hotspot/surge models. For a scheduled event it predicts what changes
compared with the same hours on normal weeks:

- **where extra riders come from** before the event and **where they go** afterwards,
- **traffic**: how much slower short local trips get in the venue zone and its neighbors,
- **rider wait** (NYC only), **fare per mile**, and **driver pay per hour with a passenger** (NYC only),
- extra pickups and dropoffs per hour at the venue.

Open `event_impact_demo.html` in a browser (one self-contained file, no internet needed). It has
both city maps, a "plan a new event" mode, and a mode that checks predictions against real
2025–26 events the models never saw.

## How "extra" is measured

Unit: a venue session (overlapping events in one venue zone are merged). Each session is compared
with the same weekday and clock hours 1–4 weeks before and after. Weeks with another event at or
next to the venue are skipped, and sessions with fewer than 2 clean comparison weeks are dropped.
Extra = event night − mean of the comparison weeks. Usable sessions: 7,135 in NYC, 3,313 in Chicago.

## Models and split

LightGBM regressors, one for flows (per origin/destination zone) and one per profile measure (per
zone and hour from 3 h before to 6 h after the start). Inputs are only things known in advance:
venue, event type, weekday, start time, estimated length, number of merged events, and the
venue's typical attendance in the training years.

Train: sessions before 2024 (Mar 2020 – Jun 2021 excluded). Validation: 2024 (early stopping).
Test: Jan 2025 – Aug 2026 (1,789 NYC and 923 Chicago sessions). This test use is separate from
the frozen hotspot/surge test in `results/test/`.

## Test results (mean absolute error; lower is better)

"Venue history" = average of past events of the same type at the same venue. "No effect" = assume
the event changes nothing. Interval = model minus venue history, 95%, 1,000 bootstrap resamples
of test sessions. Full tables: `nyc_metrics.csv`, `chicago_metrics.csv`.

| What is predicted | City | Model | Venue history | No effect | Model − history (95%) |
|---|---|---|---|---|---|
| Extra departures, session total (trips) | NYC | 117.5 | 130.6 | 221.0 | −15.6 to −10.6 |
| Extra departures, session total (trips) | Chicago | 253.0 | 277.3 | 428.7 | −33.3 to −15.7 |
| Extra arrivals, session total (trips) | NYC | 115.3 | 115.7 | 209.9 | −2.4 to +1.9 |
| Extra arrivals, session total (trips) | Chicago | 272.0 | 274.3 | 580.7 | −10.3 to +5.1 |
| Extra pickups per hour, venue zone | NYC | 39.6 | 40.8 | 48.0 | −1.5 to −0.8 |
| Local speed change (%), venue zone | NYC | 6.61 | 6.65 | 6.86 | −0.07 to +0.00 |
| Local speed change (%), venue zone | Chicago | 6.04 | 6.07 | 6.96 | −0.07 to +0.01 |
| Rider wait change (s), venue zone | NYC | 52.0 | 51.9 | 57.1 | −0.3 to +0.5 |
| Fare per mile change (%), venue zone | NYC | 9.03 | 9.06 | 8.98 | −0.09 to +0.04 |
| Fare per mile change (%), venue zone | Chicago | 14.0 | 14.6 | 13.6 | −0.79 to −0.49 |
| Driver pay per trip-hour change (%), venue zone | NYC | 5.69 | 5.75 | 6.63 | −0.11 to −0.00 |

Top-10 predicted zones capture 27–30% of a session's extra trips in NYC (best possible 46%) and
67–69% in Chicago (best possible 80%); the model and venue history are equal on this.

## What this supports

- **Events have a clear, repeatable footprint.** Both the model and venue history cut the error
  of "no effect" roughly in half for extra trips. Typical measured effects on test events:
  after Knicks games at MSG, about +140 pickups in the peak hour, waits about 100 s longer and
  driver pay per trip-hour about +19%; around Cubs games at Wrigley, local trips about 15% slower
  before the start and 17% slower afterwards, and fares per mile about +31%.
- **The learned model adds a little over a lookup table**, mainly for where riders go afterwards
  (about 10% lower error on departure totals in both cities). For arrivals, traffic, waits and
  pay it is statistically tied with venue history.
- **Hour-level traffic, wait and price changes are noisy for a single event.** Errors there are
  only slightly below "no effect"; treat those as typical patterns, not precise forecasts.
- **Effects drifted upward.** On 2025–26 Knicks games the model predicts about +58 s of extra
  wait at the peak; the measured figure is about +101 s. It would need retraining to keep up.

## Limits

- Differences from normal weeks are associations, not proven causes.
- Only completed rideshare trips are seen; riders who gave up or took transit are invisible.
- "Traffic" is the speed of rideshare trips of 3 miles or less starting in the zone, not a sensor.
- Driver pay excludes time without a passenger, so "worth it" overstates gains if drivers queue.
- Chicago has no request times or driver pay, and its fares and times are rounded.
- Event end times are estimates (concerts assumed 7:30–11 PM).
- New-event predictions cover venue and event-type pairs seen at least 25 times in training.
  New venues, playoffs and one-off crowds are not covered. One fold, one seed.

## Get the models and data without the raw trips

The trained models and the per-event data (69 MB) are in the team's Hugging Face dataset,
under `event_impact/`. From the repo root:

```sh
# models + per-event tables -> data/event_impact/
hf download MLCapstoneRideshare/rideshare-hotspots --repo-type dataset --include "event_impact/*" --local-dir data
# zone shapes and neighbors the scripts read from the Hugging Face cache
hf download MLCapstoneRideshare/rideshare-hotspots --repo-type dataset zones_nyc.parquet zones_chicago.parquet zone_adjacency.parquet
```

Then `python scripts/train_event_impact.py` retrains in under a minute and prints the accuracy
tables, and `python scripts/export_event_ui.py` rebuilds the demo. Needs lightgbm, duckdb,
pandas and geopandas (`requirements-torch.txt` environment). When trying changes, compare them
on the 2024 validation year; the 2025-26 events are the test set.

## Rebuild from raw trips

```sh
.venv-torch/bin/python scripts/build_event_impact.py --city nyc chicago   # ~2 min, needs data/trips
.venv-torch/bin/python scripts/train_event_impact.py
.venv-torch/bin/python scripts/export_event_ui.py                         # writes the HTML demo
```
