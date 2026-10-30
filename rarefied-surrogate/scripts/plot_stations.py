#!/usr/bin/env python3
"""Figure of the AS-BUILT stage-3 stations of one case (read-only; nothing is rebuilt).

Reads, from <case>/out/<set>/:
  stations.txt   the station geometry SPARTA sampled (convex parts),
  stations.json  lambda_wall and delta per wall segment, the thickness rule
                 delta = max(min(c lambda_wall, cap L), floor), expected particles,
                 budget, validation, the sizing dump;
  hist*.bin      particles actually sampled per station (per species for a mixture);
and the sizing grid dump (stations.json `source_dump`, in out/stage2b or out/stage2) for
the cell background of the zooms: cells drawn at their size h = lambda / Kn_cell,
coloured by Kn_cell.

Panels: whole body; zooms at the most upstream point, a corner (else the thinnest delta,
else the shoulder) and the most downstream point (base); lambda_wall and delta along the
wall with the binding constraint; expected vs sampled particles per station; summary.

    python3 scripts/plot_stations.py <case_dir> [--set stage3_00_thin] [--out file.png]

Default output: <case>/out/<set>/stations.png. Light (one dump read); fine on a login node
for a single case, batch many cases in a job.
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
from matplotlib.collections import PolyCollection  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402

from rarefied.moments import mixture as MX  # noqa: E402
from rarefied.sparta import stage2, stations as S_  # noqa: E402

INK, INK2, GRID, BG = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
ALT = ("#2a78d6", "#eb6834")                   # adjacent stations alternate
BIND = {"c λ": "#2a78d6", "cap": "#eb6834", "floor": "#7a5bbf"}


def source_dump(D, meta):
    name = meta.get("source_dump")
    for sub in ("stage2b", "stage2"):
        p = os.path.join(D, "out", sub, name) if name else None
        if p and os.path.exists(p) and (sub == "stage2" or os.path.exists(os.path.join(D, "in.stage2b"))):
            return p
    fs = sorted(glob.glob(os.path.join(D, "out", "stage2*", "grid.*.dump")))
    return fs[-1] if fs else None


def flen(x):
    """Length with a readable unit."""
    return ("%.3g um" % (1e6 * x)) if x < 1e-3 else ("%.3g mm" % (1e3 * x)) if x < 1 else ("%.3g m" % x)


def style(ax):
    ax.set_facecolor(BG)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def draw_stations(ax, geo, corner, lw=0.4):
    for j, g in enumerate(geo):
        c = ALT[j % 2]
        for part in g["parts"]:
            poly = S_.polygon(part, n_arc=180)
            if len(poly) >= 3:
                ax.fill(poly[:, 0], poly[:, 1], color=c, alpha=0.8 if corner[j] else 0.5, lw=0, zorder=3)
                ax.plot(np.r_[poly[:, 0], poly[:1, 0]], np.r_[poly[:, 1], poly[:1, 1]], color=c,
                        lw=1.2 * lw if corner[j] else lw, zorder=3)


def draw_body(ax, P):
    ax.fill(P[:, 0], P[:, 1], color=GRID, zorder=2)
    ax.plot(np.r_[P[:, 0], P[:1, 0]], np.r_[P[:, 1], P[:1, 1]], color=INK, lw=0.9, zorder=4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case_dir")
    ap.add_argument("--set", default="stage3_00_thin")
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-cells", action="store_true", help="skip the grid-dump cell background")
    a = ap.parse_args()
    D = os.path.abspath(a.case_dir)
    out_dir = os.path.join(D, "out", a.set)
    meta = json.load(open(os.path.join(out_dir, "stations.json")))
    row = json.load(open(os.path.join(D, "case.json")))["row"]
    cg = json.load(open(os.path.join(D, "case_gas.json")))
    P = stage2.read_surf(os.path.join(D, cg["surf"]))
    n_seg = len(P)
    L = float(row.get("L_m", np.ptp(P, axis=0).max()))
    geo_by = {g["index"]: g for g in S_.read_station_file(os.path.join(D, meta["station_file"]))}
    sts = meta["stations"]
    ids = [s["station"] for s in sts]
    geo = [geo_by[k] for k in ids]
    corner = [bool(s.get("corner", False)) for s in sts]
    segs = [S_.station_segments(s, n_seg) for s in sts]
    wind = [S_.windward(s) for s in sts]
    lam = np.array(meta["lambda_wall_m"])
    delta = np.array(meta["delta_m"])
    c_l, cap, floor = meta["c_lambda"], meta["cap_L"] * L, meta["delta_floor_m"]
    bind = np.where(delta <= floor * (1 + 1e-9), "floor", np.where(c_l * lam < cap, "c λ", "cap"))
    seglen = np.linalg.norm(np.roll(P, -1, axis=0) - P, axis=1)
    s_arc = (np.r_[0, np.cumsum(seglen)][:-1] + 0.5 * seglen) / seglen.sum()
    nrm = S_.outward_normals(P)
    mid = 0.5 * (P + np.roll(P, -1, axis=0))

    # sampled particles (mean instantaneous per station = raw count / samples), per species
    sampled, edge_max, species = None, None, []
    try:
        mix = MX.Stations(out_dir, meta, D)
        ns = mix.hdr["nsamples"]
        species = [sp for sp, _, _ in mix.species]
        sampled = {sp: np.array([mix.files[sp][1][mix.index[k]]["total_raw"] / ns for k in ids]) for sp in species}
        edge_max = max(max(f.values()) for f in mix.edge_fractions().values())
    except (FileNotFoundError, KeyError) as e:
        print("no stage-3 histograms (%s); plotting stations without sampled counts" % e)
    expected = np.array([e["particles"] for e in meta["expected_particles"]])

    dump = None if a.no_cells else source_dump(D, meta)
    cells = None
    if dump:
        d = stage2.read_dump(dump)
        ok = (d["nrho"] > 0) & (d["lam"] < 1e19) & (d["knall"] > 0)
        cells = {"x": d["xc"][ok], "y": d["yc"][ok], "kn": d["knall"][ok], "h": d["lam"][ok] / d["knall"][ok]}

    # zoom targets
    def zoom_at(i, title):
        return {"seg": int(i), "title": title}
    zooms = [zoom_at(np.argmin(mid[:, 0]), "upstream")]
    if any(corner):
        j = corner.index(True)
        zooms.append(zoom_at(segs[j][len(segs[j]) // 2], "corner C%d" % ids[j]))
    elif np.ptp(delta) > 0.01 * delta.max():
        zooms.append(zoom_at(np.argmin(delta), "thinnest δ"))
    else:
        zooms.append(zoom_at(np.argmax(mid[:, 1]), "shoulder (y max)"))
    zooms.append(zoom_at(np.argmax(mid[:, 0]), "downstream (base)"))

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.titlecolor": INK, "figure.facecolor": BG})
    fig = plt.figure(figsize=(17, 11))
    gs = fig.add_gridspec(3, 4, height_ratios=[1.0, 0.72, 0.68], hspace=0.45, wspace=0.3)

    # whole body
    ax = fig.add_subplot(gs[0, 0]); style(ax)
    draw_body(ax, P); draw_stations(ax, geo, corner)
    for j, sg in enumerate(segs):                   # wall coloured by station: visible whatever delta is
        pts = np.vstack((P[sg], P[(sg[-1] + 1) % n_seg]))
        ax.plot(pts[:, 0], pts[:, 1], color=ALT[j % 2], lw=3.2 if corner[j] else 2.4, solid_capstyle="butt",
                zorder=4.5)
    pad = 0.12 * L
    ax.set_xlim(P[:, 0].min() - pad, P[:, 0].max() + pad); ax.set_ylim(P[:, 1].min() - pad, P[:, 1].max() + pad)
    for j, k in enumerate(ids):
        if j % 3 and not corner[j]:
            continue
        m = segs[j][len(segs[j]) // 2]
        ax.annotate(("C%d" % k) if corner[j] else str(k), mid[m] + 0.07 * L * nrm[m], ha="center", va="center",
                    fontsize=7.5, color=INK if wind[j] else INK2)
    x0, y0 = P[:, 0].min() - 0.11 * L, P[:, 1].min() - 0.06 * L
    ax.annotate("", (x0 + 0.1 * L, y0), (x0, y0), arrowprops={"arrowstyle": "->", "color": INK2, "lw": 1.2})
    ax.text(x0 + 0.12 * L, y0, "U∞", color=INK2, fontsize=8, va="center")
    for z in zooms:
        ax.plot(*mid[z["seg"]], "o", ms=4, mfc="none", mec=INK, zorder=5)
    ax.set_aspect("equal")
    ax.set_title("stations (%d, %d corner); wall coloured by station,\nlabels dark = windward; o = zoom sites"
                 % (len(ids), sum(corner)), loc="left", fontsize=9)
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")

    # zooms with cell background
    norm = None
    if cells is not None:
        near = stage2.wall_distance(cells["x"], cells["y"], P) < 4 * max(delta.max(), cells["h"].min())
        kn_near = cells["kn"][near] if near.any() else cells["kn"]
        norm = LogNorm(vmin=max(kn_near.min(), 1e-3), vmax=max(kn_near.max(), kn_near.min() * 10))
    pc = None
    for col, z in enumerate(zooms, start=1):
        ax = fig.add_subplot(gs[0, col]); style(ax)
        i = z["seg"]
        c0 = mid[i]
        h_loc = 0.0
        if cells is not None:
            dd = np.hypot(cells["x"] - c0[0], cells["y"] - c0[1])
            h_loc = float(cells["h"][np.argmin(dd)])
        w = max(6 * delta[i], 8 * h_loc, 1e-3 * L)
        if cells is not None:
            sel = (np.abs(cells["x"] - c0[0]) < w + cells["h"]) & (np.abs(cells["y"] - c0[1]) < w + cells["h"])
            x, y, h = cells["x"][sel], cells["y"][sel], cells["h"][sel]
            sq = np.stack([np.column_stack((x - h / 2, y - h / 2)), np.column_stack((x + h / 2, y - h / 2)),
                           np.column_stack((x + h / 2, y + h / 2)), np.column_stack((x - h / 2, y + h / 2))], axis=1)
            pc = PolyCollection(sq, array=cells["kn"][sel], cmap="viridis", norm=norm, edgecolors="#ffffff",
                                linewidths=0.25, zorder=1)
            ax.add_collection(pc)
        draw_body(ax, P); draw_stations(ax, geo, corner, lw=1.0)
        ax.set_xlim(c0[0] - w, c0[0] + w); ax.set_ylim(c0[1] - w, c0[1] + w)
        ax.set_aspect("equal")
        kk = next((k for k, sg in zip(ids, segs) if i in sg), None)
        ax.set_title("%s, station %s\nδ %s,  λ_w %s%s" % (
            z["title"], kk, flen(delta[i]), flen(lam[i]), (",  cell h %s" % flen(h_loc)) if h_loc else ""),
            loc="left", fontsize=9)
        ax.tick_params(labelsize=7)
        ax.xaxis.set_major_locator(plt.MaxNLocator(4)); ax.yaxis.set_major_locator(plt.MaxNLocator(5))
    if pc is not None:
        cb = fig.colorbar(pc, ax=fig.axes[1:4], fraction=0.015, pad=0.01)
        cb.set_label("Kn_cell = λ / h  (%s)" % os.path.basename(dump), fontsize=8)

    # thickness along the wall
    ax = fig.add_subplot(gs[1, :3]); style(ax)
    ax.semilogy(s_arc, lam, color=INK2, lw=1.2, label="λ_wall (sizing dump)")
    ax.semilogy(s_arc, c_l * lam, color=BIND["c λ"], lw=1, ls="--", label="%g λ_wall" % c_l)
    ax.axhline(cap, color=BIND["cap"], lw=1, ls="--", label="cap %g L = %s" % (meta["cap_L"], flen(cap)))
    ax.axhline(floor, color=BIND["floor"], lw=1, ls="--", label="floor %s" % flen(floor))
    ax.semilogy(s_arc, delta, color=INK, lw=2.4, label="δ used")
    lo = min(delta.min(), floor) / 3
    for b, c in BIND.items():
        m = bind == b
        ax.scatter(s_arc[m], np.full(m.sum(), lo * 1.4), s=9, marker="s", color=c, lw=0)
    for sg in segs:
        ax.axvline(s_arc[sg[0]] - 0.5 * seglen[sg[0]] / seglen.sum(), color=GRID, lw=0.6, zorder=0)
    for j, sg in enumerate(segs):
        if not wind[j]:
            continue
        ss = s_arc[sg]
        brk = np.flatnonzero(np.diff(sg) != 1)
        for piece in np.split(np.arange(len(sg)), brk + 1):
            ax.axvspan(ss[piece[0]] - 0.5 / n_seg, ss[piece[-1]] + 0.5 / n_seg, color="#f1efe9", zorder=-1, lw=0)
    ax.set_ylim(lo, max(lam.max(), cap) * 3)
    ax.set_xlim(0, 1)
    ax.set_xlabel("wall arc length / perimeter (clockwise from segment 0);  shaded = windward stations;  "
                  "bottom strip = binding constraint (blue c λ, orange cap, purple floor)")
    ax.set_ylabel("length [m]")
    ax.grid(True, color=GRID, lw=0.5, which="major")
    ax.legend(frameon=False, ncol=5, fontsize=8, loc="upper left")
    nb = {b: int((bind == b).sum()) for b in BIND}
    ax.set_title("thickness: δ = max(min(%g λ_wall, %g L), floor);  binding: %s" % (
        c_l, meta["cap_L"], ", ".join("%s %d" % (b, n) for b, n in nb.items())), loc="left", fontsize=10)

    # particles per station
    ax = fig.add_subplot(gs[2, :3]); style(ax)
    x = np.arange(len(ids))
    ax.bar(x - 0.2, expected, 0.38, color=GRID, edgecolor=INK2, lw=0.5, label="expected (stage-2 counts)")
    if sampled:
        bottom = np.zeros(len(ids))
        for q, sp in enumerate(species):
            ax.bar(x + 0.2, sampled[sp], 0.38, bottom=bottom, color=ALT[q % 2] if len(species) > 1 else ALT[0],
                   alpha=0.85, label="sampled, %s" % sp)
            bottom += sampled[sp]
    ax.axhline(meta["budget"]["n_min"], color=INK, lw=1, ls="--", label="n_min %g" % meta["budget"]["n_min"])
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([("C%d" % k) if c else str(k) for k, c in zip(ids, corner)], fontsize=7)
    for t, w_ in zip(ax.get_xticklabels(), wind):
        t.set_color(INK if w_ else INK2)
    ax.set_xlabel("station (dark = windward)")
    ax.set_ylabel("particles in station\n(mean per sample)")
    ax.grid(True, axis="y", color=GRID, lw=0.5)
    ax.legend(frameon=False, ncol=4, fontsize=8, loc="upper left")
    ax.set_title("particle budget: ppc factor %s, %d sampling steps" % (meta["ppc_factor"], meta["n_sample"]),
                 loc="left", fontsize=10)

    # summary
    ax = fig.add_subplot(gs[1:, 3]); ax.axis("off")
    v = {k: [r[k] for r in meta["validation"]] for k in meta["validation"][0]}
    b = meta["budget"]
    lines = [row["case"], "gas %s, Kn %.3g, M %.3g, Tw %.4g K" % (cg.get("gas", "?"), row["kn"], row["mach"],
                                                              row["T_wall_K"]),
             ("L %.4g m, λ∞ %s" % (L, flen(row["mfp_inf_m"]))) if "mfp_inf_m" in row else "L %.4g m" % L, "",
             "set %s (offset %.3f)" % (a.set, meta.get("offset", 0.0)),
             "%d wall segments, %d stations (%d corner)" % (n_seg, len(ids), sum(corner)),
             "δ %s - %s" % (flen(delta.min()), flen(delta.max())),
             "λ_wall %s - %s" % (flen(lam.min()), flen(lam.max())),
             "λ_wall / δ max %.3g" % (lam / delta).max(), "",
             "budget:", "  emptiest expected %.0f (n_min %g)" % (b["emptiest_station_particles_stage3"], b["n_min"]),
             "  samples %d (nevery %s)" % (meta["n_sample"], meta.get("nevery", "?"))]
    if sampled:
        tot = sum(sampled.values())
        lines += ["  sampled per station min %.0f, median %.0f" % (tot.min(), np.median(tot)),
                  "  sampled / expected median %.2f" % np.median(tot / np.maximum(expected, 1e-30)),
                  "  edge-bin weight max %.1e" % edge_max]
    lines += ["", "validation (Monte Carlo per station):",
              "  area in body       max %.2f%%" % (100 * max(v["frac_slab_area_in_body"])),
              "  wall distance / δ  max %.3f" % max(v["max_dist_over_delta"]),
              "  near-wall coverage min %.1f%%" % (100 * min(v["band_coverage"])),
              "  overlap w/ others  max %.2f%%" % (100 * max(v["frac_overlap_other_stations"])), "",
              "sizing dump: %s" % (os.path.relpath(dump, D) if dump else "none")]
    if cells is not None:
        from scipy.spatial import cKDTree
        _, j = cKDTree(np.column_stack((cells["x"], cells["y"]))).query(mid)   # nearest gas cell per segment
        r = delta / cells["h"][j]
        lines += ["δ / near-wall cell h  min %.2f, median %.2f" % (r.min(), np.median(r))]
    ax.text(0, 1, "\n".join(lines), va="top", ha="left", family="monospace", fontsize=8.5, color=INK)

    fig.suptitle("%s: stage-3 stations as sampled (%s)" % (row["case"], a.set), x=0.06, ha="left", fontsize=13,
                 color=INK)
    out = a.out or os.path.join(out_dir, "stations.png")
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print(out)


if __name__ == "__main__":
    main()
