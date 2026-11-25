#!/usr/bin/env python3
"""Exploratory figure (not for publication): pairplot of all 27 station-table inputs, coloured by shape family.

    source env.sh
    python3 scripts/figures/fig_all_inputs_pairplot.py [--root $SCRATCH/air_campaign_v2] [--out docs/figures/all_inputs_pairplot]

Stations, filter and flow-aligned signs as scripts/figures/fig_inputs_pairplot.py; inputs are
features.station_table.INPUTS, in that order. Colour: the case's shape family (manifest `family`), Set1 order from the
style. Axis scales: as fig_inputs_pairplot.py for its 12 inputs, symlog for du_t/dn, dp/ds, Cp, Ch (heavy tails); for
the rest "auto" picks log (positive, > 2 decades), symlog (two-signed, max |x| > 100 x median |x|; linthresh = the
decade of the median |x|) or linear, and prints the choice. --families keeps a subset (each family keeps its colour).
The figure is about 30 in square; the PNG is written at 150 dpi, the scatter is rasterized in the SVG.
"""

import argparse
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")

from rarefied.features import station_table as ST  # noqa: E402
from rarefied.plotting import save, use_style  # noqa: E402
from rarefied.plotting.pairplot import pairplot  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig_inputs_pairplot as FI  # noqa: E402

# every family in campaign v2, in colour order, so a family keeps its colour in any subset
FAMILIES = ["biconvex", "c_blob", "diamond", "diamond_sharp", "ellipse", "fourier_blob", "naca4", "superellipse"]

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# station_table input: (axis label: name on two lines, symbol on the third; scale or "auto")
LABELS = {"geo_kappa_L": ("Wall\ncurvature\n" r"$\kappa L$", ("symlog", 1.0)),
          "geo_alpha": ("Local\nincidence\n" r"$\alpha$ [rad]", "linear"),
          "geo_theta_c": ("Centroid\nangle\n" r"$\theta_c$ [rad]", "linear"),
          "geo_r_c_L": ("Centroid\ndistance\n" r"$r_c/L$", "linear"),
          "nx": ("Wall normal\n$x$ component\n" r"$n_x$", "linear"),
          "ny": ("Wall normal\n$y$ component\n" r"$n_y$", "linear"),
          "geo_s_frac": ("Arc-length\nfraction\n" r"$s/s_{\mathrm{tot}}$", "linear"),
          "Kn_inf": ("Knudsen\nnumber\n" r"$\mathrm{Kn}$", "log"),
          "M_inf": ("Mach\nnumber\n" r"$M_\infty$", "linear"),
          "Tw_Tinf": ("Wall\ntemperature\n" r"$T_w/T_\infty$", "auto"),
          "Re_D": ("Reynolds\nnumber\n" r"$\mathrm{Re}_\infty$", "log"),
          "n_w_ninf": ("Wall\ndensity\n" r"$n_w/n_\infty$", "log"),
          "T_gas_Tinf": ("Wall gas\ntemperature\n" r"$T_g/T_\infty$", "linear"),
          "T_jump_Tinf": ("Temperature\njump\n" r"$\Delta T_j/T_\infty$", "auto"),
          "u_slip_U": ("Slip\nvelocity\n" r"$u_s/U_\infty$", "linear"),
          "p_w_rhoU2": ("Wall\npressure\n" r"$p_w/\rho_\infty U_\infty^2$", "auto"),
          "p_probe_rhoU2": ("Probe\npressure\n" r"$p_{\mathrm{probe}}/\rho_\infty U_\infty^2$", "auto"),
          "lam_w_L": ("Wall mean\nfree path\n" r"$\lambda_w/L$", "auto"),
          "Kn_GLL": ("Gradient-length\nKnudsen number\n" r"$\mathrm{Kn}_{\mathrm{GLL}}$", "auto"),
          "dTdn_L_Tinf": ("Normal $T$\ngradient\n" r"$L\,\partial_n T/T_\infty$", ("symlog", 10.0)),
          "dutdn_L_U": ("Normal $u_t$\ngradient\n" r"$L\,\partial_n u_t/U_\infty$", ("symlog", 1.0)),
          "drhodn_L_rhoinf": (r"Normal $\rho$" "\ngradient\n" r"$L\,\partial_n\rho/\rho_\infty$",
                              ("symlog", 10.0)),
          "dpds_L_rhoU2": ("Tangential\n$p$ gradient\n" r"$L\,\partial_s p/\rho_\infty U_\infty^2$", ("symlog", 0.1)),
          "dTds_L_Tinf": ("Tangential\n$T$ gradient\n" r"$L\,\partial_s T/T_\infty$", ("symlog", 0.01)),
          "Cp_cfd": ("Pressure\ncoefficient (NS)\n" r"$C_p$", ("symlog", 0.1)),
          "Cf_cfd": ("Skin friction\n(NS)\n" r"$C_f$", ("symlog", 0.1)),
          "Ch_cfd": ("Heat transfer\ncoefficient (NS)\n" r"$C_h$", ("symlog", 0.1))}


def auto_scale(x):
    x = x[np.isfinite(x)]
    a = np.abs(x[x != 0])
    if x.min() > 0:
        return "log" if x.max() / x.min() > 100 else "linear"
    if x.min() < 0 < x.max() and a.max() > 100 * np.median(a):
        return ("symlog", float(10.0 ** np.floor(np.log10(np.median(a)))))
    return "linear"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=os.path.expandvars("$SCRATCH/air_campaign_v2"))
    ap.add_argument("--out", default=os.path.join(REPO, "docs/figures/all_inputs_pairplot"))
    ap.add_argument("--families", nargs="+", default=FAMILIES, choices=FAMILIES, help="shape families to keep")
    a = ap.parse_args()

    with np.errstate(divide="ignore"):                   # log(density_ratio) of empty stations; filtered out
        X, fam, _ = FI.load(a.root, ST.INPUTS)
    keep = np.isin(fam, a.families)
    X, fam = {k: v[keep] for k, v in X.items()}, fam[keep]
    params = []
    for k in ST.INPUTS:
        label, scale = LABELS[k]
        if scale == "auto":
            scale = auto_scale(X[k])
            print("  %-16s auto scale: %s" % (k, scale))
        params.append((k, label, scale))
    use_style()
    fig = pairplot(X, params, size=30, s=1, alpha=0.4, bins=30, rasterized=True, groups=fam, order=FAMILIES)
    paths = save(fig, a.out, dpi=150)
    print("wrote %s (%d stations, %d families)" % (", ".join(paths), len(fam), len(set(fam))))


if __name__ == "__main__":
    main()
