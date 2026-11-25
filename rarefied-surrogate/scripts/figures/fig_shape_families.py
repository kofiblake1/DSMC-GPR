#!/usr/bin/env python3
"""Figure: one example body from each shape family of campaign v2.

    source env.sh
    python3 scripts/figures/fig_shape_families.py [--out docs/figures/shape_families]

- **Seven panels:** diamond_sharp is not its own panel; the "diamond" panel shows a sharp-diamond example.
- **Bodies:** drawn as in the thumbnails of fig_gp_surface_fluxes.py (grey fill, black outline), from the SPARTA
  wall polyline, in the orientation flown (freestream along +x), scaled to unit streamwise extent.
- **Examples:** the held-out cases of the `--pick best` surface-flux figure.
- **Layout:** a tall rectangle, four bodies on the left and three on the right. Each panel is as tall as its
  body, with a small fixed gap; the shorter column is centred.

Writes <out>.svg and <out>.png.
"""

import argparse
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fig_gp_surface_fluxes import outline  # noqa: E402
from rarefied.plotting import save, use_style  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# (panel title, example case): left column first, then right column
EXAMPLES = [("biconvex", "c004_biconvex_3"), ("c\\_blob", "c090_c_blob_16"),
            ("diamond", "c148_diamond_sharp_13"), ("ellipse", "c088_ellipse_7"),
            ("fourier\\_blob", "c218_fourier_blob_18"), ("naca4", "c189_naca4_7"),
            ("superellipse", "c010_superellipse_0")]


def draw_shapes(fig, box, root, colours=None, label=0.22, gap=0.12, side=0.15, fontsize=10, pad=0.03,
                align="center"):
    """Place the seven example bodies in box = (left, bottom, width, height) [in], four in a left column and three
    in a right one (the shorter centred), each panel as tall as its body plus a label strip. The panel width is the
    largest that fits the box. colours: optional {family title: colour} to fill each body (a colour key).
    pad: margin around each body, in units of its streamwise extent, so sharp tips and the outline stroke are not
    cut off at the panel edge. align: "center" or "left" (start the columns at the box's left edge)."""
    left, bottom, BW, BH = box
    W, H = fig.get_size_inches()
    bodies = []
    for title, case in EXAMPLES:
        P = outline(root, case)
        bodies.append((title, (np.vstack([P, P[:1]]) - [P[:, 0].min(), P[:, 1].min()]) / np.ptp(P[:, 0])))
    cols = [list(range(4)), list(range(4, 7))]                       # left: four, right: three
    span = lambda Q: Q[:, 1].max() + 2 * pad                        # body height plus margins, per unit width
    col_h = lambda w: [sum(w * span(bodies[i][1]) + label for i in c) + gap * (len(c) - 1) for c in cols]
    w = min((BW - side) / 2, min((BH - label * len(c) - gap * (len(c) - 1)) /
                                 sum(span(bodies[i][1]) for i in c) for c in cols))  # w = panel width
    ch = col_h(w)
    x_left = left if align == "left" else left + 0.5 * (BW - (2 * w + side))
    for j, c in enumerate(cols):
        top = bottom + BH - 0.5 * (BH - ch[j])
        for i in c:
            title, Q = bodies[i]
            h = w * span(Q) + label
            ax = fig.add_axes([(x_left + j * (w + side)) / W, (top - h) / H, w / W, h / H])
            fc = colours.get(title.replace("\\_", "_"), "0.9") if colours else "0.9"
            # the panel spans the body plus `pad` on every side (x: 1 + 2 pad wide, scaled to the panel width w)
            Qs = (Q + pad) / (1 + 2 * pad)
            ax.fill(*Qs.T, color=fc, lw=0, alpha=0.75 if colours else 1.0, clip_on=False)
            ax.plot(*Qs.T, color="k", lw=0.8, clip_on=False, solid_joinstyle="round")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, Qs[:, 1].max() + pad / (1 + 2 * pad) + label / w)
            ax.set_aspect("equal")
            ax.axis("off")
            ax.text(0.5, Qs[:, 1].max() + pad / (1 + 2 * pad), title, ha="center", va="bottom", fontsize=fontsize)
            top -= h + gap


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=os.path.expandvars("$SCRATCH/air_campaign_v2"))
    ap.add_argument("--out", default=os.path.join(REPO, "docs", "figures", "shape_families"))
    a = ap.parse_args()
    use_style()
    w, label, gap, side = 1.9, 0.22, 0.12, 0.15          # panel width, label height, gap, side margin [in]
    pad = 0.03
    hmax = []
    for _, case in EXAMPLES:
        P = outline(a.root, case)
        hmax.append(np.ptp(P[:, 1]) / np.ptp(P[:, 0]) + 2 * pad)
    H = max(sum(w * hmax[i] + label for i in c) + gap * (len(c) - 1) for c in (range(4), range(4, 7)))
    fig = plt.figure(figsize=(2 * w + 3 * side, H))
    draw_shapes(fig, (side, 0, 2 * w + side, H), a.root, label=label, gap=gap, side=side, pad=pad)
    print("wrote", ", ".join(save(fig, a.out)))


if __name__ == "__main__":
    main()
