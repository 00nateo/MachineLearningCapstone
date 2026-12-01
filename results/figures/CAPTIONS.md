# Figures: captions, sources, and how to rebuild

All four figures cover NYC, fold 3. Each comes as a vector PDF (for the LaTeX report, fonts
embedded) and a 300-dpi PNG (for slides). The number tables behind them are in
`results/test/TEST_RESULTS.md` and the CSVs in `results/test/` and `results/figures/inputs/`.

**Rebuild:** `.venv-torch/bin/python scripts/figure_data.py`, then
`python scripts/make_figures.py` in any environment with matplotlib, pandas and numpy.
`figure_data.py` expects `scripts/score_test.py` to have been run for both `--split calibrate`
and `--split test`.

**Sources and attribution (for reuse in the class survey):** pickups come from NYC TLC
High-Volume For-Hire Vehicle trip records, aggregated by the team to taxi-zone hours. Zone
boundaries are NYC TLC taxi zones. Weather warnings come from the National Weather Service
API. Sports and concert schedules come from ESPN and setlist.fm, collected by the team
pipeline. The figures were made by the team and may be reused in the class report.

## Figure 1: `fig1_hotspot_monthly`

Monthly F1 of top-decile hotspot calls for LightGBM and a 4-week same-hour average, Jan 2024 –
Aug 2026 (263 taxi zones; 2.31M zone-hours in 2024, 3.84M in the test period). Top panel:
monthly F1. Bottom panel: monthly difference, LightGBM minus baseline, in F1 points. The shaded
area is the held-out test period, scored once after the models were frozen
(`results/test/TEST_FREEZE.md`). The overall gaps come with 95% day-block bootstrap intervals
(1,000 resamples of days). LightGBM was trained on Feb 2019 – Dec 2022, excluding Mar 2020 –
Jun 2021.

## Figure 2: `fig2_surge_phases`

Surge detection on the held-out test period, split by whether the previous hour was already a
surge. A surge means pickups ≥ 1.5× the zone's past-only baseline (median of the same weekday
and hour over the prior 8 weeks), in zone-hours whose baseline is at least 10 rides/h. The test
period has 3.33M eligible zone-hours and 97,938 surge hours. Whiskers are 95% day-block bootstrap
intervals. Persistence repeats the previous hour's label, so it can never call a new surge.
Model cutoffs were chosen on 2023.

## Figure 3: `fig3_conformal`

Global split-conformal abstention on the LightGBM hotspot probabilities at α = 0.05. The
threshold was fit on Jan – Jun 2024 and applied unchanged. Coverage is the share of zone-hours
whose prediction set contains the true label. Gray: Jul – Dec 2024 reference. Blue: test period.
Overall coverage stays near the 0.95 target, but true hotspots, major-event hours, and hotspots
during weather warnings fall well short. The 2024 estimate for hotspots during weather warnings
rests on only 378 hotspot zone-hours. "Weather warning" means an active NWS warning for an NYC
county. "Major event" means a scheduled sports or concert event at a mapped venue zone.

## Figure 4: `fig4_zone_map`

Where demand is high vs. where it jumps, over the test period (Jan 2025 – Aug 2026). Left: share
of hours each taxi zone is in the citywide top 10% of pickups. Right: share of hours with
pickups ≥ 1.5× the zone's own baseline. Gray zones never meet the 10 rides/h eligibility floor.
Newark Airport (zone 1, in New Jersey) is omitted. The top 20 of 263 zones account for 55% of
hotspot hours, and only 16% of surge hours are also hotspots.
