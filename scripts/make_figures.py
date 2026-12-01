#!/usr/bin/env python
"""Report/spotlight figures from committed CSVs only (results/test/, results/figures/inputs/).

  fig1_hotspot_monthly   LightGBM vs 4-week average, monthly F1 2024 -> Aug 2026, and the gap
  fig2_surge_phases      recall / precision on new vs ongoing surges, test, 95% day-block CIs
  fig3_conformal         global conformal coverage by subgroup, Jul-Dec 2024 vs test (alpha 0.05)
  fig4_zone_map          where hotspots vs surges happen, test period

Writes results/figures/<name>.pdf (vector, fonts embedded) and .png (300 dpi).
Needs only matplotlib, pandas, numpy. Run scripts/figure_data.py first for its inputs.
Usage: python scripts/make_figures.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import patheffects
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Patch, Polygon
from matplotlib.collections import PatchCollection

ROOT = Path(__file__).resolve().parents[1]
TEST, DATA, OUT = ROOT / "results" / "test", ROOT / "results" / "figures" / "inputs", ROOT / "results" / "figures"

# Reference palette (light mode), validated: blue / orange / aqua, all-pairs CVD dE >= 9.2.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, WASH, NODATA = "#e1e0d9", "#c3c2b7", "#f0efec", "#d6d5cf"
BLUE_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
ORANGE_RAMP = ["#fde3d6", "#f9c0a5", "#f49a72", "#eb6834", "#c94f1f", "#9c3b15", "#6e290e"]
LINE_W = 1.5    # 2px at 96 dpi
DOT = 5         # marker diameter in points (>= 8px)

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "text.color": INK, "axes.labelcolor": INK2,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.labelcolor": INK2, "ytick.labelcolor": INK2, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.5, "legend.frameon": False,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "pdf.fonttype": 42, "ps.fonttype": 42, "axes.titlelocation": "left", "axes.titlecolor": INK,
})


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"-> results/figures/{name}.pdf / .png")


def ygrid(ax):
    ax.grid(axis="y")
    ax.set_axisbelow(True)


# ---------------------------------------------------------------- figure 1
def fig_hotspot_monthly():
    m = pd.read_csv(DATA / "hotspot_monthly.csv")
    m["date"] = pd.to_datetime(m["month"]) + pd.Timedelta(days=14)
    wide = m.pivot_table(index="date", columns="model", values="f1").sort_index()
    gap = 100 * (wide["lightgbm"] - wide["avg_4wk"])
    key = "lightgbm minus avg_4wk"
    test_gap = pd.read_csv(TEST / "nyc_fold3_test_hotspot_ci.csv").set_index("comparison").loc[key]
    cal_gap = pd.read_csv(DATA / "hotspot_ci_2024.csv").set_index("comparison").loc[key]
    split = pd.Timestamp("2025-01-01")
    start, end = wide.index.min() - pd.Timedelta(days=20), wide.index.max() + pd.Timedelta(days=20)

    fig, (ax, bx) = plt.subplots(2, 1, figsize=(5.5, 3.5), sharex=True,
                                 gridspec_kw=dict(height_ratios=[2.1, 1.15], hspace=0.12))
    for a in (ax, bx):
        a.axvspan(split, end, color=WASH, lw=0, zorder=0)
        a.axvline(split, color=AXIS, lw=0.8, zorder=1)
    for col, color, label in (("avg_4wk", ORANGE, "4-week average (baseline)"), ("lightgbm", BLUE, "LightGBM")):
        ax.plot(wide.index, wide[col], color=color, lw=LINE_W, solid_capstyle="round",
                solid_joinstyle="round", label=label, zorder=3)
        ax.plot(wide.index[-1], wide[col].iloc[-1], "o", ms=DOT, color=color, mec="white", mew=1.2, zorder=4)
        name = "4-week avg" if col == "avg_4wk" else "LightGBM"
        ax.annotate(f"{name} {wide[col].iloc[-1]:.3f}", (wide.index[-1], wide[col].iloc[-1]),
                    xytext=(6, 0), textcoords="offset points", va="center", fontsize=7.5, color=INK2)
    ygrid(ax)
    ax.set_ylim(0.78, 0.88)
    ax.set_yticks([0.78, 0.80, 0.82, 0.84, 0.86, 0.88])
    ax.set_ylabel("Monthly F1")
    ax.set_title("Top-10% hotspot calls, NYC: the model's edge disappears on held-out months")
    ax.text(pd.Timestamp("2024-01-08"), 0.786, "2024: development year", fontsize=7.5, color=INK2)
    ax.text(split + pd.Timedelta(days=8), 0.786, "Jan 2025 – Aug 2026: held-out test, scored once",
            fontsize=7.5, color=INK2)
    ax.legend(loc="upper left", ncol=2, handlelength=1.6, borderaxespad=0.2)

    colors = np.where(gap.to_numpy() >= 0, BLUE, ORANGE)
    bx.bar(gap.index, gap.to_numpy(), width=20, color=colors, lw=0, zorder=3)
    bx.axhline(0, color=AXIS, lw=0.8, zorder=2)
    ygrid(bx)
    bx.set_ylim(-4, 9.5)
    bx.set_yticks([-2, 0, 2, 4, 6])
    bx.set_ylabel("LightGBM − baseline\n(F1 points)")

    def summary(label, g):
        return (f"{label}: {100 * g.estimate:+.1f} points\n"
                f"95% CI {100 * g.ci_low:+.1f} to {100 * g.ci_high:+.1f}")
    bx.text(pd.Timestamp("2024-01-08"), 9.2, summary("2024 overall", cal_gap), fontsize=7, color=INK2, va="top")
    bx.text(split + pd.Timedelta(days=8), 9.2, summary("Test overall", test_gap), fontsize=7, color=INK2, va="top")
    bx.legend(handles=[Patch(color=BLUE, label="LightGBM better"), Patch(color=ORANGE, label="baseline better")],
              loc="upper right", ncol=1, handlelength=1.0, borderaxespad=0.1, fontsize=7)
    bx.set_xlim(start, end)
    bx.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
    bx.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    save(fig, "fig1_hotspot_monthly")


# ---------------------------------------------------------------- figure 2
def fig_surge_phases():
    ci = pd.read_csv(TEST / "nyc_fold3_test_surge_ci.csv")
    met = pd.read_csv(TEST / "nyc_fold3_test_surge_metrics.csv")
    models = [("persistence_label", "Persistence (prior hour)", ORANGE),
              ("lightgbm_full", "LightGBM", BLUE), ("torch_improved", "PyTorch MLP", AQUA)]
    phases = [("onset", "New surge\n(prior hour normal)"), ("continuation", "Ongoing surge\n(prior hour surging)")]
    counts = met[(met.condition == "all")].set_index(["model", "phase"])["positives"]

    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.45), sharey=True, gridspec_kw=dict(wspace=0.14))
    bar_h, step = 0.22, 0.26
    for ax, (metric, title) in zip(axes, (("recall", "Recall: share of true surges caught"),
                                          ("precision", "Precision: share of surge calls that were right"))):
        for gi, (phase, _) in enumerate(phases):
            for mi, (model, _, color) in enumerate(models):
                y = gi + (mi - 1) * step  # top-to-bottom in legend order (axis is inverted)
                row = ci[(ci.phase == phase) & (ci.comparison == model) & (ci.metric == metric)].iloc[0]
                undefined = metric == "precision" and model == "persistence_label" and phase == "onset"
                if undefined:
                    ax.text(0.01, y, "n/a – never calls a new surge", va="center", fontsize=6.8, color=INK2)
                    continue
                ax.barh(y, row.estimate, height=bar_h, color=color, lw=0, zorder=3)
                if row.estimate > 0:
                    ax.errorbar(row.estimate, y, xerr=[[row.estimate - row.ci_low], [row.ci_high - row.estimate]],
                                fmt="none", ecolor=INK, elinewidth=0.7, capsize=1.6, capthick=0.7, zorder=4)
                if phase == "onset":
                    label = "0 – cannot predict a start" if row.estimate == 0 else f"{row.estimate:.2f}"
                    ax.text(row.ci_high + 0.02 if row.estimate > 0 else 0.01, y, label, va="center",
                            fontsize=7, color=INK2)
        ax.set_xlim(0, 1.0)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
        ax.grid(axis="x")
        ax.set_axisbelow(True)
        ax.set_title(title)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(phases)))
    axes[0].set_yticklabels([f"{lab}\n{counts[('lightgbm_full', p)]:,} surge hours" for p, lab in phases])
    axes[0].invert_yaxis()
    handles = [Patch(color=c, label=lab) for _, lab, c in models]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.55, -0.07), handlelength=1.0)
    save(fig, "fig2_surge_phases")


# ---------------------------------------------------------------- figure 3
def fig_conformal():
    c = pd.read_csv(TEST / "nyc_fold3_test_conformal.csv")
    c = c[c.alpha == 0.05]
    rows = [("all", "coverage", "All zone-hours"), ("all", "coverage_hotspot", "True hotspots only"),
            ("major event", "coverage", "Major-event hours"), ("NWS warning", "coverage", "Weather-warning hours"),
            ("NWS warning", "coverage_hotspot", "Weather-warning hours,\ntrue hotspots only")]
    periods = [("2024H2 reference", "Jul–Dec 2024 (reference)", MUTED), ("test", "Test, Jan 2025–Aug 2026", BLUE)]
    hot = json.loads((DATA / "conformal_counts.json").read_text())["test"]
    n_hot = {"all": hot["hotspots_all"], "NWS warning": hot["hotspots_nws_warning"]}

    fig, ax = plt.subplots(figsize=(5.5, 2.35))
    ax.axvline(0.95, color=INK2, lw=0.9, zorder=2)
    ax.text(0.952, -0.75, "target 0.95", fontsize=7, color=INK2, va="center")
    for i, (cond, col, _) in enumerate(rows):
        vals = [c[(c.period == p) & (c.condition == cond)].iloc[0][col] for p, _, _ in periods]
        ax.plot(vals, [i, i], color=AXIS, lw=1.2, zorder=2, solid_capstyle="round")
        for (p, lab, color), v in zip(periods, vals):
            ax.plot(v, i, "o", ms=DOT + 1, color=color, mec="white", mew=1.2, zorder=3, label=lab if i == 0 else None)
        if col == "coverage_hotspot":
            n_label = f"n = {int(n_hot[cond]):,} hotspots"
        else:
            n_label = f"n = {int(c[(c.period == 'test') & (c.condition == cond)].iloc[0]['n']):,}"
        side = 1 if vals[1] >= vals[0] else -1
        ax.annotate(f"{vals[1]:.2f}", (vals[1], i), xytext=(7 * side, 0), textcoords="offset points",
                    ha="left" if side > 0 else "right", va="center", fontsize=7.5, color=INK)
        ax.text(1.005, i, n_label, fontsize=6.8, color=INK2, va="center")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[2] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(rows) - 0.5, -1.1)
    ax.set_xlim(0.66, 1.0)
    ax.set_xticks([0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00])
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.set_xlabel("Coverage: share of zone-hours whose conformal set contains the true label (α = 0.05)")
    ax.set_title("Conformal abstention: coverage holds overall, not for hotspots or bad-weather hours")
    ax.legend(loc="upper left", ncol=2, handletextpad=0.3, borderaxespad=0.1, columnspacing=1.2)
    save(fig, "fig3_conformal")


# ---------------------------------------------------------------- figure 4
def rings(geom):
    polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
    return [np.asarray(p[0]) for p in polys]  # exterior rings; zone holes are negligible at this scale


def fig_zone_map():
    gj = json.loads((DATA / "nyc_zones.geojson").read_text())
    rates = pd.read_csv(DATA / "zone_rates.csv").set_index("zone")
    stats = json.loads((DATA / "zone_stats.json").read_text())
    feats = [f for f in gj["features"] if f["properties"]["zone"] != 1]  # Newark Airport (NJ) omitted
    panels = [("hotspot_share", "Hotspots\nshare of hours in the citywide top 10%", BLUE_RAMP, 1.0,
               [0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"]),
              ("surge_share", "Surges\nshare of hours ≥ 1.5× the zone's own normal", ORANGE_RAMP, 0.10,
               [0, 0.025, 0.05, 0.075, 0.10], ["0%", "2.5%", "5%", "7.5%", "≥10%"])]
    places = {132: ("JFK", (8, -10)), 138: ("LaGuardia", (4, 10)), 161: ("Midtown", (-34, 4))}
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 3.05), gridspec_kw=dict(wspace=0.04))
    for ax, (col, title, ramp, vmax, ticks, labels) in zip(axes, panels):
        cmap, norm = LinearSegmentedColormap.from_list(col, ramp), Normalize(0, vmax, clip=True)
        patches, colors = [], []
        for f in feats:
            z = f["properties"]["zone"]
            ineligible = col == "surge_share" and rates.loc[z, "eligible_share"] == 0
            color = NODATA if ineligible else cmap(norm(rates.loc[z, col]))
            for ring in rings(f["geometry"]):
                patches.append(Polygon(ring, closed=True))
                colors.append(color)
        ax.add_collection(PatchCollection(patches, facecolor=colors, edgecolor="white", linewidth=0.25))
        for f in feats:
            z = f["properties"]["zone"]
            if z in places:
                name, offset = places[z]
                center = np.concatenate(rings(f["geometry"])).mean(axis=0)
                ax.annotate(name, center, xytext=offset, textcoords="offset points", fontsize=6.5, color=INK,
                            ha="left" if offset[0] >= 0 else "right", va="center",
                            arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5, shrinkA=0, shrinkB=1),
                            path_effects=[patheffects.withStroke(linewidth=1.8, foreground="white")])
        ax.autoscale_view()
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title, fontsize=7.8)
        cax = ax.inset_axes([0.05, -0.04, 0.55, 0.035])
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal", ticks=ticks)
        cb.ax.set_xticklabels(labels)
        cb.outline.set_visible(False)
        cb.ax.tick_params(length=2, labelsize=6.8)
    axes[1].legend(handles=[Patch(color=NODATA, label="never surge-eligible\n(< 10 rides/h baseline)")],
                   loc="upper left", fontsize=6.8, handlelength=1.0, borderaxespad=0.0)
    axes[0].text(0.0, -0.17, f"Top 20 of {stats['zones']} zones hold {stats['top20_share_of_hotspot_hours']:.0%} "
                 f"of hotspot hours. Only {stats['share_of_surge_hours_that_are_hotspots']:.0%} of surge hours "
                 "are also hotspots.", transform=axes[0].transAxes, fontsize=7, color=INK2)
    save(fig, "fig4_zone_map")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fig_hotspot_monthly()
    fig_surge_phases()
    fig_conformal()
    fig_zone_map()


if __name__ == "__main__":
    main()
