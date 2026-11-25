#!/usr/bin/env python3
"""Figure: how training data are gathered. NS (AERO-F) and DSMC (SPARTA) pressure around one body, side by side,
with the surface sampling stations overlaid.

    source env.sh
    srun -p dev -c 2 --mem=16G -t 00:30:00 python3 scripts/figures/fig_case_fields_stations.py \
        [--case c039_fourier_blob_16] [--out docs/figures/case_fields_stations]

- **Left: NS.** The converged AERO-F solution, the last output step of postpro/Pressure.xpost, on the z = 0 plane of
  the fluid mesh (aerof.stations.read_plane).
- **Right: DSMC.** SPARTA stage-3 cell pressure (`thermal/grid press`, f_AVG[2]) averaged over every grid dump in the
  station sampling window (stations.json `sample_steps`), on the adapted grid's cell centres (Delaunay;
  triangles inside the body masked).
- **Colour:** both panels show p/p_inf on the same log colour scale (p_inf from each solver's freestream).
- **Stations:** the stage-3 station regions (stations.json station_file, drawn with sparta.stations.polygon), filled
  in alternating colours. Each is a thin strip of thickness delta along the wall, the same regions on both solvers
  (DECISIONS M6). The DSMC velocity histograms are sampled inside them; the CFD wall state, the GP inputs, is
  averaged over the same arcs.
- **Station markers:** at full scale the strips are thinner than the outline, so each station's centre (the
  length-weighted midpoint of its wall segments) is marked with a dot in the same alternating colours.
- **Inset:** a zoom on the stagnation region shows the strips at their true thickness.
- **Coordinates:** x/L, y/L about the body centroid; flow from the left.

Writes <out>.svg and <out>.png (default docs/figures/case_fields_stations).
"""

import argparse
import glob
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from matplotlib.path import Path  # noqa: E402
from matplotlib.tri import Triangulation  # noqa: E402

from rarefied.aerof import stations as CS  # noqa: E402
from rarefied.plotting import save, use_style  # noqa: E402
from rarefied.sparta import stage2, stations as S_  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
K_B = 1.380649e-23


def last_xpost_step(path):
    """The last time step of an ASCII xpost file, read from its final n lines only."""
    with open(path) as f:
        f.readline()
        n = int(f.readline())
    lines = open(path).read().splitlines()
    return np.array(lines[-n:], float)


def ns_pressure(root, case):
    """AERO-F z = 0 plane: (triangulation, p)."""
    top = os.path.join(root, "aerof", case, "sources", case + ".top")
    ids, xy, tris, _ = CS.read_plane(top)
    p = last_xpost_step(os.path.join(root, "aerof", case, "simulations", case, "postpro", "Pressure.xpost"))[ids]
    return Triangulation(xy[:, 0], xy[:, 1], tris), p


def dsmc_pressure(root, case, steps):
    """SPARTA stage-3 cell centres and pressure averaged over the dumps in the sampling window."""
    out = os.path.join(root, "sparta", case, "out", "stage3_00_thin")
    dumps = [f for f in sorted(glob.glob(os.path.join(out, "grid.*.dump")))
             if steps[0] < int(os.path.basename(f).split(".")[1]) <= steps[1]]
    total, xy = None, None
    for f in dumps:
        a = np.loadtxt(f, skiprows=9)
        a = a[np.argsort(a[:, 0])]                       # cell id order
        if total is None:
            xy, total = a[:, 1:3], np.zeros(len(a))
        total += a[:, 6]                                 # f_AVG[2] = thermal pressure [Pa]
    return xy, total / len(dumps), len(dumps)


def mask_body(tri, P, max_edge):
    """Mask triangles whose centroid is inside the body, or with an edge longer than max_edge (hull artefacts)."""
    t = tri.triangles
    cx, cy = tri.x[t].mean(1), tri.y[t].mean(1)
    inside = Path(P).contains_points(np.column_stack([cx, cy]))
    edge = np.max([np.hypot(tri.x[t[:, i]] - tri.x[t[:, (i + 1) % 3]], tri.y[t[:, i]] - tri.y[t[:, (i + 1) % 3]])
                   for i in range(3)], axis=0)
    tri.set_mask(inside | (edge > max_edge))
    return tri


def station_centres(P, meta):
    """Length-weighted midpoint of each station's wall segments (as scripts/gp_fluxes.py)."""
    mid = 0.5 * (P + np.roll(P, -1, axis=0))
    seg_len = np.linalg.norm(np.roll(P, -1, axis=0) - P, axis=1)
    out = []
    for sm in meta["stations"]:
        segs = S_.station_segments(sm, len(P))
        out.append(np.average(mid[segs], axis=0, weights=seg_len[segs]))
    return np.array(out)


def draw_body_and_stations(ax, P, polys, colours, centres=None):
    ax.fill(*np.vstack([P, P[:1]]).T, color="0.8", lw=0, zorder=2)
    ax.plot(*np.vstack([P, P[:1]]).T, color="k", lw=0.6, zorder=3)
    for k, parts in enumerate(polys):
        for poly in parts:
            ax.fill(*poly.T, color=colours[k % 2], lw=0, zorder=4)
    if centres is not None:                                         # full scale: one dot per station
        for k, (x, y) in enumerate(centres):
            ax.plot(x, y, "o", ms=3.2, mfc=colours[k % 2], mec="k", mew=0.4, zorder=5)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=os.path.expandvars("$SCRATCH/air_campaign_v2"))
    ap.add_argument("--case", default="c039_fourier_blob_16")
    ap.add_argument("--window", type=float, nargs=4, default=[-2.0, 2.5, -1.75, 1.75],
                    help="x0 x1 y0 y1 in units of L about the centroid")
    ap.add_argument("--out", default=os.path.join(REPO, "docs", "figures", "case_fields_stations"))
    a = ap.parse_args()
    R, c = a.root, a.case
    D = os.path.join(R, "sparta", c)
    row = json.load(open(os.path.join(D, "case.json")))["row"]
    acase = json.load(open(os.path.join(R, "aerof", c, "case.json")))
    L = float(acase["ref_length"])
    P = stage2.read_surf(os.path.join(D, json.load(open(os.path.join(D, "case_gas.json")))["surf"]))
    meta = json.load(open(os.path.join(D, "out", "stage3_00_thin", "stations.json")))
    stations = S_.read_station_file(os.path.join(D, meta["station_file"]))
    polys = [[S_.polygon(part) for part in st["parts"]] for st in stations]

    tri_ns, p_ns = ns_pressure(R, c)
    xy_ds, p_ds, n_dumps = dsmc_pressure(R, c, meta["sample_steps"])
    p_inf_ns = float(acase["flow"]["pressure"])
    p_inf_ds = row["n_inf"] * K_B * row["T_inf_K"]
    ok = p_ds > 0
    tri_ds = Triangulation(xy_ds[ok, 0], xy_ds[ok, 1])
    cell = np.sqrt(np.ptp(xy_ds[:, 0]) * np.ptp(xy_ds[:, 1]) / len(xy_ds))
    mask_body(tri_ds, P, 6 * cell)
    print("NS: %d plane nodes; DSMC: %d cells, %d dumps in the sampling window" % (len(p_ns), ok.sum(), n_dumps))

    # everything in x/L, y/L about the body centroid
    c0 = P.mean(axis=0)
    to = lambda x, y: ((x - c0[0]) / L, (y - c0[1]) / L)
    Pn = np.column_stack(to(P[:, 0], P[:, 1]))
    polys_n = [[np.column_stack(to(q[:, 0], q[:, 1])) for q in parts] for parts in polys]
    cen = station_centres(P, meta)
    cen_n = np.column_stack(to(cen[:, 0], cen[:, 1]))
    tri_ns.x, tri_ns.y = to(tri_ns.x, tri_ns.y)
    tri_ds.x, tri_ds.y = to(tri_ds.x, tri_ds.y)

    r_ns, r_ds = p_ns / p_inf_ns, p_ds[ok] / p_inf_ds
    hi = np.nanpercentile(np.r_[r_ns, r_ds], 99.9)
    norm = LogNorm(vmin=0.3, vmax=hi)

    use_style()
    cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    colours = ("w", cycle[1])
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.2), sharey=True)
    x0, x1, y0, y1 = a.window
    i_le = int(np.argmin(Pn[:, 0]))                                  # zoom on the stagnation region
    zoom = (Pn[i_le, 0] - 0.04, Pn[i_le, 0] + 0.08, Pn[i_le, 1] - 0.06, Pn[i_le, 1] + 0.06)
    for ax, tri, val, title in ((axes[0], tri_ns, r_ns, "Navier--Stokes (AERO-F)"),
                                (axes[1], tri_ds, r_ds, "DSMC (SPARTA)")):
        im = ax.tripcolor(tri, np.clip(val, norm.vmin, None), norm=norm, cmap="viridis", shading="gouraud",
                          rasterized=True)
        draw_body_and_stations(ax, Pn, polys_n, colours, cen_n)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect("equal")
        ax.grid(False)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel(r"$x/L$")
        # zoom inset on the stagnation region: the strips at their true thickness
        ins = ax.inset_axes([0.56, 0.03, 0.42, 0.42])
        ins.tripcolor(tri, np.clip(val, norm.vmin, None), norm=norm, cmap="viridis", shading="gouraud",
                      rasterized=True)
        draw_body_and_stations(ins, Pn, polys_n, colours)
        ins.set_xlim(zoom[0], zoom[1])
        ins.set_ylim(zoom[2], zoom[3])
        ins.set_aspect("equal")
        ins.set_xticks([])
        ins.set_yticks([])
        ins.grid(False)
        for side in ins.spines.values():
            side.set_edgecolor("w")
        ax.indicate_inset_zoom(ins, edgecolor="w", alpha=0.9)
    axes[0].set_ylabel(r"$y/L$")
    cb = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.02)
    cb.set_label("Pressure\n" r"$p/p_\infty$")
    fam = str(row["family"]).replace("_", r"\_")
    fig.suptitle(r"%s, $\mathbf{Kn=%.3g}$, $M_\infty=%.2g$, $T_w=%.0f$ K"
                 % (fam, row["kn"], row["mach"], row["T_wall_K"]), fontsize=10, y=0.93)
    paths = save(fig, a.out)
    print("wrote %s" % ", ".join(paths))


if __name__ == "__main__":
    main()
