# Test-period freeze record (NYC fold 3)

Written **2026-11-29, before any test label was scored**. Everything listed here was
trained and saved on 2026-10-28 (see file times and `frozen_sha256.txt`). Nothing below is
retrained, re-thresholded or re-selected after test scoring. Any later model change must be
reported as post-test exploration, not as a held-out result.

## Test period

- Fold 3 `test` split: **2025-01-01 → 2026-08-31** (20 months, 608 days).
- Hotspot rows: 3,837,170 zone-hours (263 zones; every month and day present).
- Surge-eligible rows (baseline ≥ 10 rides/h): 3,330,390.
- Includes NYC congestion pricing (from 2025-01-05) and the case-study days in
  `MODELING_PLAN.md` (UNGA week Sept 2025, Knicks title night 2026-06-13).

## Frozen models and decision rules

| Task | Model | Artifact | Decision rule (chosen without test data) |
|---|---|---|---|
| Hotspot | Seasonal naive | rule | top decile of pickups at h−168, per hour |
| Hotspot | 4-week average | rule | top decile of mean pickups at h−168…h−672, per hour |
| Hotspot | LightGBM full | `data/models/nyc_fold3.txt` | top decile of score, per hour |
| Hotspot | PyTorch MLP full | `data/models/nyc_fold3_torch.pt` | top decile of score, per hour |
| Surge | Persistence (strict) | rule | previous hour's surge label |
| Surge | Surged last hour | rule | `ratio_lag1 ≥ 1.5` |
| Surge | LightGBM full | `data/models/nyc_fold3_surge150.txt` | score ≥ 0.2283 (2023) |
| Surge | LightGBM deployable | `data/models/nyc_fold3_surge150_deployable.txt` | score ≥ 0.2219 (2023) |
| Surge | PyTorch original | `data/models/nyc_fold3_surge150_torch.pt` | score ≥ 0.1926 (2023) |
| Surge | PyTorch improved (primary neural) | `data/models/nyc_fold3_surge150_torch_improved.pt` | joint policy: onset 0.2444, continuation 0.1839, unknown 0.2226 (2023) |
| Surge | PyTorch deployable + events, off-venue | `data/models/nyc_fold3_surge150_torch_deployable_events_offvenue.pt` | score ≥ 0.2290 (2023); off-venue rows only |
| Abstention | Global split conformal on LightGBM hotspot | `scripts/conformal.py` rule | q fit on calibrate rows before 2024-07-01; α ∈ {0.01, 0.02, 0.05, 0.10, 0.15, 0.20} |

**Not scored:** LightGBM hotspot *deployable*. Its model and predictions are only on the ARC
cluster, not on this machine.

## Primary comparisons, declared before scoring

1. Hotspot: LightGBM full − 4-week average F1 gap, with a 95% day-block bootstrap interval.
2. Surge: PyTorch improved and LightGBM full vs. strict persistence, overall and on
   **onset** (prior hour not a surge) and **continuation** rows; paired day-block intervals.
3. Conformal at α = 0.05: coverage overall, hotspot-class coverage, and major-event coverage,
   test vs. the Jul–Dec 2024 reference.

Everything else (per-condition, monthly, 2025 vs 2026, off-venue/event model) is secondary.

## Procedure

`scripts/score_test.py` reads only the saved prediction files and the label tables. It
recomputes the two rule-based baselines on test with the same code path as `baseline.py`, applies the
saved calls, and writes `data/results/test/*.csv`. These are copied to `results/test/`.
Bootstrap: 1,000 resamples of whole test days, seed 42, with the same resampled days for every model
(paired gaps).
