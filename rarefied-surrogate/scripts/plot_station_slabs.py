#!/usr/bin/env python3
"""Proof-of-concept figure: Kn-aware near-wall slab stations on a SPARTA case.

SUPERSEDED for finished cases by scripts/plot_stations.py, which draws the as-built
stage-3 stations. This script REBUILDS stations with its own delta rule (default
min(1 lambda, 0.05 L), no floor or offset), so its figure differs from what was sampled.
Keep it for the geometry-only preview of a new shape (--uniform-delta-L).

Reads a case's .surf and a time-averaged grid dump (deck_air layout), sets the
slab thickness delta = min(c * lambda_wall, cap) along the wall, builds the
stations, validates them, and writes a PNG plus the SPARTA region commands.

    python3 scripts/plot_station_slabs.py <case_dir> [--dump out/grid.000005000.dump]
"""

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402

from rarefied.sparta import stage2, stations  # noqa: E402

INK, INK2, SURF, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"
ALT = ("#2a78d6", "#eb6834")          # categorical slots 1, 2: adjacent stations alternate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case_dir")
    ap.add_argument("--dump", default=None)
    ap.add_argument("--c", type=float, default=1.0, help="delta = c * lambda_wall")
    ap.add_argument("--cap-L", type=float, default=0.05, help="delta cap, fraction of L")
    ap.add_argument("--n-stations", type=int, default=30)
    ap.add_argument("--label", default="stage-1 averages")
    ap.add_argument("--uniform-delta-L", type=float, default=None,
                    help="geometry-only: skip the dump, delta = this x L everywhere (synthetic)")
    ap.add_argument("--manifest", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                    "config/campaigns/air_m5-10_80-120km_kn0.01-5_tw500-2500/manifest.csv"),
                    help="campaign manifest, used when the case has no stage2_sizing.json")
    a = ap.parse_args()

    D = os.path.abspath(a.case_dir)
    case = os.path.basename(D)
    synthetic = a.uniform_delta_L is not None
    dump = None if synthetic else (a.dump or sorted(glob.glob(os.path.join(D, "out", "grid.*.dump")))[-1])
    sz_path = os.path.join(D, "stage2_sizing.json")
    if os.path.exists(sz_path):
        sizing = json.load(open(sz_path))
        h_in, lam_inf = sizing["h_inner_m"], sizing["lam_inf_m"]
    elif not synthetic:
        import csv
        row = next(r for r in csv.DictReader(open(a.manifest)) if r["case"] == case)
        h_in, lam_inf = float(row["cell_inner_m"]), float(row["mfp_inf_m"])
    P = stage2.read_surf(os.path.join(D, case + ".surf"))
    L = np.ptp(P, axis=0).max()
    if synthetic:
        lam_inf = None
        lam_w = np.full(len(P), a.uniform_delta_L * L)
        delta = lam_w.copy()
    else:
        d = stage2.read_dump(dump)
        lam_w = stations.wall_lambda(P, d, 2 * h_in)
        delta = np.minimum(a.c * lam_w, a.cap_L * L)
    st = stations.build(P, delta, n_stations=a.n_stations)
    val = stations.validate(P, delta, st)
    regions = stations.sparta_regions(st)
    with open(os.path.join(D, "stations_poc.regions"), "w") as f:
        f.write("\n".join(regions) + "\n")

    seg_len = np.linalg.norm(np.roll(P, -1, axis=0) - P, axis=1)
    s = np.r_[0, np.cumsum(seg_len)][:-1] / seg_len.sum()

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK,
                         "figure.facecolor": SURF, "axes.facecolor": SURF})
    fig = plt.figure(figsize=(13, 8.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.35, 1], hspace=0.38, wspace=0.22)
    stag = P[np.argmin(P[:, 0])]
    shoulder = P[np.argmax(P[:, 1])]
    i_st, i_sh = np.argmin(P[:, 0]), np.argmax(P[:, 1])
    fmt = lambda x: ("%.2g cm" % (100 * x)) if x < 1 else ("%.2g m" % x)
    views = [("Whole body", None),
             ("Windward / stagnation (x min): δ = %s" % fmt(delta[i_st]), (stag, max(8 * delta[i_st] + 0.01 * L, 3 * delta[i_st]))),
             ("Shoulder (y max): δ = %s" % fmt(delta[i_sh]), (shoulder, max(0.04 * L, 3 * delta[i_sh])))]
    for col, (title, win) in enumerate(views):
        ax = fig.add_subplot(gs[0, col])
        ax.fill(P[:, 0], P[:, 1], color=GRID, zorder=1)
        for j, stn in enumerate(st):
            colr = ALT[j % 2]
            for part in stn["parts"]:
                poly = stations.polygon(part)
                if len(poly) >= 3:
                    ax.add_patch(Polygon(poly, closed=True, facecolor=colr, edgecolor=colr,
                                         alpha=0.85 if stn["corner"] else 0.55,
                                         lw=0.8 if stn["corner"] else 0.3, zorder=2))
        ax.plot(np.r_[P[:, 0], P[:1, 0]], np.r_[P[:, 1], P[:1, 1]], color=INK, lw=0.9, zorder=3)
        if win is None:
            pad = 0.08 * L
            ax.set_xlim(P[:, 0].min() - pad, P[:, 0].max() + pad)
            ax.set_ylim(P[:, 1].min() - pad, P[:, 1].max() + pad)
            nrms = stations.outward_normals(P)
            for j in range(len(st)):                            # sparse labels + every corner station
                if j % 5 and not st[j]["corner"]:
                    continue
                m = st[j]["segs"][len(st[j]["segs"]) // 2]
                lab = ("C%d" % j) if st[j]["corner"] else str(j)
                ax.annotate(lab, P[m] + 0.07 * L * nrms[m], color=INK, ha="center", va="center", fontsize=8)
        else:
            c, w = win
            ax.set_xlim(c[0] - w, c[0] + w)
            ax.set_ylim(c[1] - w, c[1] + w)
            ax.plot(*c, "o", ms=3, color=INK, zorder=4)
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_xlabel("x [m]")
        if col == 0:
            ax.set_ylabel("y [m]")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    ax = fig.add_subplot(gs[1, :2])
    if not synthetic:
        ax.plot(s, lam_w, color=ALT[0], lw=2, label="λ near wall (from %s)" % a.label)
        ax.axhline(lam_inf, color=INK2, lw=1, ls="--")
        ax.text(0.995, lam_inf, "λ∞", color=INK2, ha="right", va="bottom", fontsize=8)
    ax.plot(s, delta, color=ALT[1], lw=2, label=("synthetic δ = %.3g L (no DSMC data)" % a.uniform_delta_L)
            if synthetic else "slab thickness δ = min(%.3g λ, %.3g L)" % (a.c, a.cap_L))
    for stn in st:                                          # mark corner stations on the arc axis
        if stn["corner"]:
            g = stn["segs"]
            brk = np.flatnonzero(np.diff(g) != 1)             # wraps past station 0
            for piece in np.split(g, brk + 1):
                ax.axvspan(s[piece[0]], s[piece[-1]] + 2e-3, color=GRID, zorder=0)
    ax.set_yscale("log")
    ax.set_xlabel("wall arc length / perimeter (from station 0 on the +x ray, clockwise)")
    ref = [delta.min(), delta.max(), lam_w.min(), lam_w.max()] + ([lam_inf] if lam_inf else [])
    lo_, hi_ = min(ref), max(ref)
    ax.set_ylim(lo_ / 2, hi_ * 2)
    ax.set_ylabel("length [m]")
    ax.grid(True, color=GRID, lw=0.6)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_title("Kn-aware thickness along the wall", fontsize=10, loc="left")

    ax = fig.add_subplot(gs[1, 2])
    ax.axis("off")
    nslab = sum(r["slabs"] for r in val)
    nwedge = sum(r["wedges"] for r in val)
    ncorner = sum(r["corner"] for r in val)
    v = {k: [r[k] for r in val] for k in val[0]}
    txt = [f"{case}", (f"Kn {lam_inf / L:.3g} (λ∞ / largest extent)" if lam_inf else "geometry only"),
           f"{len(P)} wall segments -> {len(st)} stations ({ncorner} corner)",
           f"{nslab} slabs + {nwedge} wedges ({(nslab + nwedge) / len(st):.1f} parts / station)",
           f"{len(regions)} SPARTA region commands", "",
           "validation (Monte-Carlo, per station):",
           f"  slab area in body  max {max(v['frac_slab_area_in_body']):.2%}",
           f"  wall distance / δ  max {max(v['max_dist_over_delta']):.3f}",
           f"  near-wall coverage min {min(v['band_coverage']):.1%}",
           f"  overlap w/ others  max {max(v['frac_overlap_other_stations']):.2%}", "",
           f"δ range {delta.min():.3g} - {delta.max():.3g} m",
           (f"λ_wall / λ∞ range {lam_w.min() / lam_inf:.2f} - {lam_w.max() / lam_inf:.2f}" if lam_inf else ""),
           "", (f"λ from: {a.label}" if not synthetic else "δ: synthetic, uniform"),
           (f"({os.path.basename(dump)})" if dump else "")]
    ax.text(0, 1, "\n".join(txt), va="top", ha="left", family="monospace", fontsize=8.5, color=INK)

    fig.suptitle("Near-wall sampling stations: slabs on the SPARTA wall polyline, thickness from local λ",
                 x=0.06, ha="left", fontsize=12, color=INK)
    out = os.path.join(D, "stations_poc.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(out)
    print(json.dumps({"stations": len(st), "corner_stations": ncorner, "slabs": nslab, "wedges": nwedge,
                      "max_overlap": max(v["frac_overlap_other_stations"]),
                      "max_slab_area_in_body": max(v["frac_slab_area_in_body"]),
                      "max_dist_over_delta": max(v["max_dist_over_delta"]),
                      "min_coverage": min(v["band_coverage"])}))


if __name__ == "__main__":
    main()
