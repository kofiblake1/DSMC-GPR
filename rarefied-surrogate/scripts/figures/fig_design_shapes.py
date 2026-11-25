#!/usr/bin/env python3
"""Figure: the campaign v2 design pairplot, cases coloured by shape family, with one example body per family beside
it as the colour key.

    source env.sh
    python3 scripts/figures/fig_design_shapes.py [--out docs/figures/design_shapes]

- **Left:** the pairplot of fig_campaign_pairplot.py (Mach, altitude, wall temperature, Kn; every campaign case,
  the manifest less excluded_cases.txt).
  - Each case is coloured by its shape family, in the fixed family colour order (FAMILIES in
    fig_all_inputs_pairplot.py).
  - The diagonal shows one histogram per family.
  - Sharp diamonds are coloured as "diamond", matching the shape panel; diamond_sharp keeps its unused colour slot so
    no other family's colour moves.
- **Right:** the seven example bodies of fig_shape_families.py, filled with their family's colour. This is the
  legend.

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
from fig_all_inputs_pairplot import FAMILIES  # noqa: E402
from fig_campaign_pairplot import MANIFEST, PARAMS, load  # noqa: E402
from fig_shape_families import draw_shapes  # noqa: E402
from rarefied.plotting import save, use_style  # noqa: E402
from rarefied.plotting.pairplot import pairplot  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", default=MANIFEST)
    ap.add_argument("--root", default=os.path.expandvars("$SCRATCH/air_campaign_v2"))
    ap.add_argument("--out", default=os.path.join(REPO, "docs", "figures", "design_shapes"))
    a = ap.parse_args()

    rows = load(a.manifest)
    X = {p: np.array([float(r[p]) for r in rows]) for p, _, _ in PARAMS}
    family = np.array(["diamond" if r["family"] == "diamond_sharp" else r["family"] for r in rows])

    use_style()
    size, key_w = 6.5, 3.0                                           # pairplot square, key column width [in]
    fig = pairplot(X, PARAMS, size=size, groups=family, order=FAMILIES, legend=False)
    # widen the figure for the key, keeping the pairplot's physical size and position
    # (subplots_adjust moves each diagonal panel's hidden twin axis with its parent)
    sp = fig.subplotpars
    fig.set_size_inches(size + key_w, size)
    scale = size / (size + key_w)
    fig.subplots_adjust(left=sp.left * scale, right=sp.right * scale)
    cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    colours = {f: cycle[k % len(cycle)] for k, f in enumerate(FAMILIES)}
    top = max(ax.get_position().y1 for ax in fig.axes) * size
    bottom = min(ax.get_position().y0 for ax in fig.axes) * size
    right = max(ax.get_position().x1 for ax in fig.axes) * (size + key_w)     # pairplot's right edge [in]
    draw_shapes(fig, (right + 0.25, bottom, key_w - 0.3, top - bottom), a.root, colours=colours, fontsize=9,
                align="left")
    paths = save(fig, a.out)
    print("wrote %s (%d cases)" % (", ".join(paths), len(rows)))


if __name__ == "__main__":
    main()
