#!/usr/bin/env python3
"""Figure: the final AERO-F and SPARTA meshes around one body, side by side (companion to
fig_case_fields_stations.py).

    source env.sh
    srun -p dev -c 2 --mem=16G -t 00:30:00 python3 scripts/figures/fig_case_meshes.py [--case c039_fourier_blob_16]

Two figures, AERO-F left and SPARTA right:
  <out>_full     each solver's whole computational domain (the SPARTA box is outlined on the AERO-F panel)
  <out>_closeup  the near-body window of fig_case_fields_stations.py, with the same stagnation-region inset, the
                 surface stations as dots, and in the inset the station strips at true thickness

Meshes:
- **AERO-F:** the z = 0 plane triangles of the fluid mesh (sources/<case>.top, aerof.stations.read_plane): the
  boundary-layer prisms seen in the plane, then the far-field triangulation.
- **SPARTA:** the adapted Cartesian grid that stage 3 sampled on (out/stage2/grid.stage2.sparta, which stage 3
  restarts from). Cell extents are decoded from the SPARTA cell IDs: a 45 x 45 root grid, then 2 x 2 refinement per
  level, each level's child index packed into bit fields. The decoded centres match the stage-3 dumps.
- **Coordinates:** x/L, y/L about the body centroid; flow from the left. Writes .svg and .png (mesh lines
  rasterized inside the SVG).
"""

import argparse
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection, PolyCollection  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from rarefied.aerof import stations as CS  # noqa: E402
from rarefied.plotting import save, use_style  # noqa: E402
from rarefied.sparta import stage2, stations as S_  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ----------------------------------------------------------------------------------------------------------
# Mesh readers
# ----------------------------------------------------------------------------------------------------------
def aerof_edges(root, case):
    """Unique edges of the AERO-F z = 0 plane triangulation: (E, 2, 2) endpoints, and the triangle count."""
    _, xy, tris, _ = CS.read_plane(os.path.join(root, "aerof", case, "sources", case + ".top"))
    e = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    return xy[e], len(tris)


def sparta_cells(root, case):
    """SPARTA cells as (N, 4) [xlo, xhi, ylo, yhi], decoded from the cell IDs of the stage-2 grid file, plus the
    box and the refinement levels."""
    d = os.path.join(root, "sparta", case, "out", "stage2")
    lines = open(os.path.join(d, "grid.stage2.sparta")).read().split("\n")
    levels = [(int(w[0]), int(w[1])) for w in (l.split() for l in lines)
              if len(w) == 4 and w[3].startswith("level-")]
    ids = [int(l) for l in lines[lines.index("Cells") + 2:] if l.strip()]
    box = [float(v) for v in open(os.path.join(d, "grid_desc.stage2.txt")).read().split("\n")[1].split()[1:5]]
    nbits = [(nx * ny).bit_length() for nx, ny in levels]       # bits per level's child index (SPARTA id_bits)

    def decode(cid):
        x0, x1, y0, y1 = box
        shift = 0
        for (nx, ny), nb in zip(levels, nbits):
            ich = (cid >> shift) & ((1 << nb) - 1)             # 1-based child index at this level; 0 = stop
            if ich == 0:
                break
            ix, iy = (ich - 1) % nx, (ich - 1) // nx
            dx, dy = (x1 - x0) / nx, (y1 - y0) / ny
            x0, y0 = x0 + ix * dx, y0 + iy * dy
            x1, y1 = x0 + dx, y0 + dy
            shift += nb
        return x0, x1, y0, y1

    return np.array([decode(i) for i in ids]), box, levels


# ----------------------------------------------------------------------------------------------------------
# Drawing
# ----------------------------------------------------------------------------------------------------------
def draw_mesh(ax, kind, mesh, window, lw):
    """Mesh lines clipped to the window (with a margin), rasterized."""
    x0, x1, y0, y1 = window
    mx, my = 0.05 * (x1 - x0), 0.05 * (y1 - y0)
    if kind == "aerof":
        E = mesh
        keep = ((E[:, :, 0].max(1) >= x0 - mx) & (E[:, :, 0].min(1) <= x1 + mx) &
                (E[:, :, 1].max(1) >= y0 - my) & (E[:, :, 1].min(1) <= y1 + my))
        ax.add_collection(LineCollection(E[keep], colors="k", linewidths=lw, rasterized=True))
    else:
        c = mesh
        keep = (c[:, 1] >= x0 - mx) & (c[:, 0] <= x1 + mx) & (c[:, 3] >= y0 - my) & (c[:, 2] <= y1 + my)
        quads = [[(a, b), (e, b), (e, f), (a, f)] for a, e, b, f in c[keep][:, [0, 1, 2, 3]]]
        ax.add_collection(PolyCollection(quads, facecolors="none", edgecolors="k", linewidths=lw, rasterized=True))


def draw_body(ax, P, polys=None, centres=None, colours=None):
    ax.fill(*np.vstack([P, P[:1]]).T, color="0.8", lw=0, zorder=3)
    ax.plot(*np.vstack([P, P[:1]]).T, color="k", lw=0.6, zorder=4)
    for k, parts in enumerate(polys or []):
        for poly in parts:
            ax.fill(*poly.T, color=colours[k % 2], lw=0, zorder=5, alpha=0.85)
    for k, (x, y) in enumerate(centres if centres is not None else []):
        ax.plot(x, y, "o", ms=3.2, mfc=colours[k % 2], mec="k", mew=0.4, zorder=6)


def style_axes(ax, window, xlabel=True):
    ax.set_xlim(window[0], window[1])
    ax.set_ylim(window[2], window[3])
    ax.set_aspect("equal")
    ax.grid(False)
    if xlabel:
        ax.set_xlabel(r"$x/L$")


# ----------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=os.path.expandvars("$SCRATCH/air_campaign_v2"))
    ap.add_argument("--case", default="c039_fourier_blob_16")
    ap.add_argument("--window", type=float, nargs=4, default=[-2.0, 2.5, -1.75, 1.75],
                    help="close-up window x0 x1 y0 y1 in units of L about the centroid (as the pressure figure)")
    ap.add_argument("--out", default=os.path.join(REPO, "docs", "figures", "case_meshes"))
    a = ap.parse_args()
    R, c = a.root, a.case
    D = os.path.join(R, "sparta", c)
    row = json.load(open(os.path.join(D, "case.json")))["row"]
    L = float(json.load(open(os.path.join(R, "aerof", c, "case.json")))["ref_length"])
    P = stage2.read_surf(os.path.join(D, json.load(open(os.path.join(D, "case_gas.json")))["surf"]))
    meta = json.load(open(os.path.join(D, "out", "stage3_00_thin", "stations.json")))
    stations = S_.read_station_file(os.path.join(D, meta["station_file"]))

    E, n_tri = aerof_edges(R, c)
    cells, box, levels = sparta_cells(R, c)
    print("AERO-F: %d plane triangles, %d edges; SPARTA: %d cells, %d levels" % (n_tri, len(E), len(cells), len(levels)))

    # everything in x/L, y/L about the body centroid
    c0 = P.mean(axis=0)
    Pn = (P - c0) / L
    En = (E - c0) / L
    Cn = np.column_stack([(cells[:, 0] - c0[0]) / L, (cells[:, 1] - c0[0]) / L,
                          (cells[:, 2] - c0[1]) / L, (cells[:, 3] - c0[1]) / L])
    boxn = [(box[0] - c0[0]) / L, (box[1] - c0[0]) / L, (box[2] - c0[1]) / L, (box[3] - c0[1]) / L]
    polys = [[(S_.polygon(part) - c0) / L for part in st["parts"]] for st in stations]
    mid = 0.5 * (P + np.roll(P, -1, axis=0))
    seg_len = np.linalg.norm(np.roll(P, -1, axis=0) - P, axis=1)
    cen = np.array([np.average(mid[S_.station_segments(sm, len(P))], axis=0,
                               weights=seg_len[S_.station_segments(sm, len(P))]) for sm in meta["stations"]])
    cen = (cen - c0) / L

    use_style()
    cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    colours = (cycle[1], cycle[4])
    fam = str(row["family"]).replace("_", r"\_")
    title = r"%s, $\mathbf{Kn=%.3g}$, $M_\infty=%.2g$, $T_w=%.0f$ K" % (fam, row["kn"], row["mach"], row["T_wall_K"])
    labels = (r"AERO-F: %d triangles (z = 0 plane)" % n_tri, r"SPARTA: %d cells, %d levels" % (len(cells), len(levels)))

    # ---- full: each solver's whole domain
    full_ns = [En[:, :, 0].min(), En[:, :, 0].max(), En[:, :, 1].min(), En[:, :, 1].max()]
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.4))
    for ax, kind, mesh, win, lab in ((axes[0], "aerof", En, full_ns, labels[0]), (axes[1], "sparta", Cn, boxn, labels[1])):
        draw_mesh(ax, kind, mesh, win, lw=0.04 if kind == "aerof" else 0.15)   # thin: show the grading
        draw_body(ax, Pn)
        style_axes(ax, win)
        ax.set_title(lab, fontsize=10)
    axes[0].add_patch(Rectangle((boxn[0], boxn[2]), boxn[1] - boxn[0], boxn[3] - boxn[2], fill=False,
                                ec=cycle[0], lw=1.0, zorder=7))
    axes[0].text(boxn[1], boxn[3] + 0.6, "SPARTA domain", color=cycle[0], fontsize=8, va="bottom", ha="right",
                 bbox={"fc": "w", "ec": "none", "pad": 1.0})
    axes[0].set_ylabel(r"$y/L$")
    fig.suptitle(title, fontsize=10, y=0.98)
    fig.tight_layout()
    print("wrote", ", ".join(save(fig, a.out + "_full")))
    plt.close(fig)

    # ---- close-up: the pressure-figure window, stations, and the stagnation inset
    i_le = int(np.argmin(Pn[:, 0]))
    zoom = (Pn[i_le, 0] - 0.04, Pn[i_le, 0] + 0.08, Pn[i_le, 1] - 0.06, Pn[i_le, 1] + 0.06)
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.2), sharey=True)
    for ax, kind, mesh, lab in ((axes[0], "aerof", En, labels[0]), (axes[1], "sparta", Cn, labels[1])):
        draw_mesh(ax, kind, mesh, a.window, lw=0.15)
        draw_body(ax, Pn, centres=cen, colours=colours)
        style_axes(ax, a.window)
        ax.set_title(lab, fontsize=10)
        ins = ax.inset_axes([0.56, 0.03, 0.42, 0.42])
        draw_mesh(ins, kind, mesh, zoom, lw=0.3)
        draw_body(ins, Pn, polys=polys, colours=colours)
        style_axes(ins, zoom, xlabel=False)
        ins.set_facecolor("w")
        ins.set_xticks([])
        ins.set_yticks([])
        ax.indicate_inset_zoom(ins, edgecolor="0.3", alpha=0.9)
    axes[0].set_ylabel(r"$y/L$")
    fig.suptitle(title, fontsize=10, y=0.93)
    print("wrote", ", ".join(save(fig, a.out + "_closeup")))


if __name__ == "__main__":
    main()
