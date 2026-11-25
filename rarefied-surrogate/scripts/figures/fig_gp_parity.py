#!/usr/bin/env python3
"""Figure: GP prediction against DSMC for each of the 12 targets, on the held-out cases.

    source env.sh
    python3 scripts/figures/fig_gp_parity.py --tag final_all

Reads <root>/gp/<tag>/test_predictions.npz and summary.json (scripts/gp_train.py). One point per held-out station.
- **Stations:** every held-out station with a target value (density ratio < 10), no tail trimming; held-out cases
  were left out of training entirely.
- **Points:** coloured by shape family, in the fixed family order of scripts/figures/fig_all_inputs_pairplot.py (the
  same colours as fig_design_shapes.py). Sharp diamonds are coloured and listed as "diamond", as in the shape key;
  `--keep-sharp` shows them as their own family.
- **Error bars:** the GP's 95 % predictive interval (1.96 sigma).
- **Targets:** in the training convention: shape coefficients ĉ of the B incoming half (v1_K4) with ĉ_100 and ĉ_110
  flow-aligned, log density ratio, theta_r. All axes are linear.
- **Panel corner:** held-out R^2.

Scatter is rasterized inside the SVG. Writes <out>.svg and <out>.png (default docs/figures/gp_parity_<tag>).
"""

import argparse
import json
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fig_all_inputs_pairplot import FAMILIES  # noqa: E402
from rarefied.plotting import save, use_style  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SYMBOL = {"log_density_ratio": r"$\ln(\rho_{\mathrm{DSMC}}/\rho_{\mathrm{NS}})$", "theta_r": r"$\theta_r$"}


def symbol(t):
    return SYMBOL.get(t, r"$\hat{c}_{%s}$" % t[1:])       # shape coefficients, paper notation (t, n, s order)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=os.path.expandvars("$SCRATCH/air_campaign_v2"))
    ap.add_argument("--tag", default="final_all", help="gp/<tag> written by gp_train.py")
    ap.add_argument("--keep-sharp", action="store_true", help="show diamond_sharp as its own family")
    ap.add_argument("--out", help="output stem (default docs/figures/gp_parity_<tag>)")
    a = ap.parse_args()
    gdir = os.path.join(a.root, "gp", a.tag)
    P = np.load(os.path.join(gdir, "test_predictions.npz"))
    summary = json.load(open(os.path.join(gdir, "summary.json")))
    targets = list(summary["results"])

    use_style()
    cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    colour = {f: cycle[i % len(cycle)] for i, f in enumerate(FAMILIES)}
    ncol = 4
    nrow = -(-len(targets) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.3 * ncol, 2.3 * nrow), squeeze=False)
    for ax in axes.flat[len(targets):]:
        ax.set_visible(False)
    present = set()
    for ax, t in zip(axes.flat, targets):
        y, mu, sd, fam = P[t + "_y"], P[t + "_mu"], P[t + "_sd"], P[t + "_family"]
        if not a.keep_sharp:                               # as the design figure's shape key
            fam = np.where(fam == "diamond_sharp", "diamond", fam)
        for f in FAMILIES:
            m = fam == f
            if not m.any():
                continue
            present.add(f)
            ax.errorbar(y[m], mu[m], yerr=1.96 * sd[m], fmt="o", ms=1.5, lw=0.3, alpha=0.5, color=colour[f],
                        rasterized=True)
        lo, hi = np.percentile(np.r_[y, mu], [0.5, 99.5])
        pad = 0.05 * (hi - lo)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "k--", lw=0.6)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_aspect("equal")
        ax.text(0.04, 0.96, r"%s" "\n" r"$R^2 = %.3f$" % (symbol(t), summary["results"][t]["test_r2"]),
                transform=ax.transAxes, va="top", fontsize=8)
    for ax in axes[-1, :]:
        ax.set_xlabel("DSMC")
    for ax in axes[:, 0]:
        ax.set_ylabel("GP prediction")
    handles = [Line2D([], [], ls="", marker="o", ms=4, color=colour[f], label=f.replace("_", r"\_"))
               for f in FAMILIES if f in present]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(handles), frameon=False)
    fig.tight_layout()
    paths = save(fig, a.out or os.path.join(REPO, "docs", "figures", "gp_parity_" + a.tag), dpi=200)
    print("wrote %s" % ", ".join(paths))


if __name__ == "__main__":
    main()
