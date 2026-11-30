# Held-out test results (NYC fold 3, Jan 2025 – Aug 2026)

Scored **once on 2026-11-29**, after the models, cutoffs and primary comparisons were
frozen in `TEST_FREEZE.md` (checksums in `frozen_sha256.txt`). Nothing was retrained or
re-thresholded. Script: `scripts/score_test.py`. As a correctness check, it was first run on
2024 (`--split calibrate`), and it reproduced every previously reported 2024 number: hotspot
F1 0.858 / 0.840 / 0.812, conformal coverage 0.947 overall and 0.750 at major events, and
surge F1 0.451 / 0.446 / 0.350. Intervals are 95% day-block bootstrap intervals (1,000
resamples of the 608 test days; paired gaps use the same resampled days).

## 1. Hotspot (top-10% label): the model's lead over a 4-week average disappears

3,837,170 zone-hours, 10.2% positive.

| Model | 2024 F1 | **Test F1** (95% CI) | 2025 | 2026 (Jan–Aug) |
|---|---|---|---|---|
| Seasonal naive (same hour last week) | 0.812 | 0.814 (0.809–0.818) | 0.816 | 0.811 |
| 4-week average | 0.840 | 0.842 (0.838–0.846) | 0.843 | 0.841 |
| LightGBM full | 0.858 | 0.841 (0.839–0.844) | 0.848 | 0.832 |
| PyTorch MLP full | 0.848 | 0.825 (0.822–0.827) | 0.834 | 0.812 |

- **LightGBM − 4-week average:** +1.81 F1 points on 2024 (1.44 to 2.20), but **−0.06 on test
  (−0.36 to +0.25)**. PyTorch is below the baseline on test by 1.70 points (−2.01 to −1.39).
- **The model drifts and the baseline does not.** Comparing the same months (Jan–Aug mean
  monthly F1), LightGBM falls from 0.850 in 2025 to 0.831 in 2026, while the 4-week average goes
  from 0.849 to 0.841. From Feb 2026 on, LightGBM trails the baseline every month, by 0.9 to 2.7
  points. It wins mainly in months with abrupt calendar changes: Jan 2025 (+4.2, which is both
  the holiday season and the start of congestion pricing), Sep 2025 (+2.1), Dec 2025 (+2.5)
  and Jan 2026 (+3.0). This design cannot separate holiday effects from congestion pricing.
- **The advantage that lasts is major-event hours:** 0.819 vs 0.744 (2024: 0.815 vs 0.746).
  That is only 3,774 zone-hours (0.1%); no per-condition intervals were computed. On normal hours
  the model ties the baseline (0.841 vs 0.843).
- Calibration degrades: Brier 0.0222 → 0.0254, ECE 0.0122 → 0.0151.

## 2. Global conformal abstention: marginal coverage holds, but it hides failures

Threshold q = 0.3045 (α = 0.05), fit on Jan–Jun 2024 and applied unchanged.

| Period | Condition | n | Coverage (target 0.95) | Hotspot coverage | Abstain | Confident misses |
|---|---|---|---|---|---|---|
| 2024 H2 (reference) | all | 1,161,408 | 0.947 | 0.797 | 3.6% | 7.0% |
| **Test** | **all** | 3,837,170 | **0.944** | **0.808** | 3.5% | 6.9% |
| 2024 H2 | major event | 1,131 | 0.750 | 0.756 | 15.2% | 10.9% |
| **Test** | **major event** | 3,774 | **0.826** | 0.747 | 10.7% | 11.0% |
| 2024 H2 | NWS warning | 3,682 | 0.950 | 0.884 | 2.8% | 5.6% |
| **Test** | **NWS warning** | 79,952 | **0.933** | **0.744** | 3.6% | **13.1%** |
| Test 2026 | NWS warning | 55,756 | 0.929 | 0.737 | 3.7% | 14.1% |

- Overall coverage stays within 0.6 points of target at every α (0.987 / 0.944 / 0.894 / 0.790 at
  α = 0.01 / 0.05 / 0.10 / 0.20), with slightly more under-coverage in 2026.
- True hotspots are still under-covered (0.81). Major events stay well below target (0.83).
- **New failure condition on test: NWS-warning hours.** Confident misses on true hotspots
  roughly double (5.6% → 13.1%; 14.1% in 2026). The test period has about 20× more warning
  hours than 2024 H2, so the 2024 estimate rested on few hours.
- Conclusion: a global marginal guarantee is not condition-level reliability. This supports
  class- and condition-specific (Mondrian) thresholds as the next step.

## 3. Surge (≥ 1.5× zone baseline): the gain over persistence holds; surge starts stay hard

3,330,390 eligible zone-hours, 2.9% positive (97,938 surge hours). Of these, 65,425 are
onsets (prior hour not a surge) and 32,125 are continuations.

| Model | 2024 F1 | **Test F1** | Test AUC-PR | Onset precision / recall / F1 | Continuation F1 |
|---|---|---|---|---|---|
| Strict persistence | 0.350 | 0.337 | 0.134 | — / 0.000 / 0.000 | 0.515 |
| Surged last hour (ratio ≥ 1.5) | 0.344 | 0.333 | 0.282 | — / 0.020 / 0.035 | 0.515 |
| LightGBM full | 0.446 | 0.421 | 0.429 | 0.302 / 0.199 / 0.240 | 0.675 |
| LightGBM deployable | 0.447 | 0.423 | 0.431 | — / 0.205 / 0.244 | 0.675 |
| PyTorch original | 0.438 | 0.420 | 0.426 | — / 0.198 / 0.237 | 0.662 |
| PyTorch improved | 0.451 | **0.432** | 0.441 | 0.358 / 0.163 / 0.224 | 0.668 |

Paired F1 gaps on test (95% day-block):

| Comparison | Overall | Onset | Continuation |
|---|---|---|---|
| PyTorch improved − persistence | **+9.4** (8.9 to 9.9) | +22.4 (21.0 to 23.7) | +15.3 (14.6 to 15.9) |
| LightGBM full − persistence | **+8.4** (7.7 to 9.1) | +24.0 (22.7 to 25.2) | +16.0 (15.0 to 16.9) |
| PyTorch improved − LightGBM full | +1.0 (0.6 to 1.5) | **−1.6** (−2.3 to −0.9) | −0.7 (−1.1 to −0.2) |
| LightGBM deployable − full | +0.2 (0.1 to 0.4) | +0.4 (0.2 to 0.6) | +0.0 (−0.2 to 0.2) |

- The ~9-point gain over persistence replicates out of sample.
- **Onset recall stays at 16–20%**: 4 of 5 new surges are missed. LightGBM issues 9.5 onset
  false alarms per 1,000 non-surge zone-hours; PyTorch issues 6.0.
- Neither model family wins overall. PyTorch has higher pooled F1 because its precision is
  higher, but LightGBM is better within each phase, including onset. Report the per-phase
  numbers, not just pooled F1.
- Removing late-published inputs (deployable) costs nothing.
- No clear surge drift: same-month (Jan–Aug) mean monthly F1 is 0.387 → 0.386 for LightGBM and
  0.392 → 0.400 for PyTorch. The lower pooled 2026 F1 (0.397–0.411 vs 0.435–0.443 in 2025)
  comes from seasonality, because 2026 covers only Jan–Aug.
- By condition: major events 0.82, severe weather 0.37–0.38 (2024: 0.49–0.51), NWS warnings
  0.33–0.36, transit disruptions 0.39–0.40.

**Off-venue event model** (deployable inputs + citywide event context, trained without venue
zones) vs. PyTorch improved on the same 3,313,093 off-venue rows: overall +0.2 (−0.3 to +0.8),
onset **+2.4 (1.5 to 3.4)**, continuation +1.2 (0.7 to 1.7). This configuration changes inputs,
availability and the training population at once, so it is not an isolated test of event
features. Its major-event subgroup has 3 positives and is not interpretable.

## What this supports (for the final thesis)

- **Supported:** for routine driver positioning in NYC, a model trained through 2022 is no more
  accurate than a 4-week historical average at finding top-decile zones in 2025–26, and it falls
  behind as it ages. Its lasting advantage is limited to major-event hours. For surges, models
  beat persistence by ~9 F1 points out of sample, mostly by flagging surges that continue.
- **Not supported:** anticipating new surges (onset recall ≤ 20%); treating global conformal
  coverage as reliability during NWS warnings or major events; any claim about Chicago, other
  folds, the deployable *hotspot* model, or congestion pricing specifically.
- **Needed before broader use:** scheduled retraining and monthly monitoring against the 4-week
  baseline; Mondrian (class × condition) thresholds; replication on Chicago or folds 1–2;
  repeated seeds for PyTorch.

## Not scored / limits

- LightGBM hotspot *deployable*: its model and predictions exist only on the ARC cluster.
- One fold, one city, one seed per model. No per-condition bootstrap intervals.
- Congestion pricing is not isolated: no split of zones inside vs. outside the congestion zone.
- The event catalog is a retrospective snapshot, not what was known at forecast time.
