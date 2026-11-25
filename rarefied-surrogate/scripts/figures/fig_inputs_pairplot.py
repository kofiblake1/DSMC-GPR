#!/usr/bin/env python3
"""Figure: pairplot of the 12 station-level GP inputs over the campaign v2 training stations.

    source env.sh
    python3 scripts/figures/fig_inputs_pairplot.py [--root $SCRATCH/air_campaign_v2] [--out docs/figures/inputs_pairplot]

One point per station: passing cases in <root>/ledger.json, stations with a B v1_K4 incoming target and density
ratio < 10 (the training filter of scripts/quick_cv.py). Inputs from features.station_table.case_rows. The signed
tangential inputs (u_slip/U, dT/ds, Cf; also du_t/dn, dp/ds when loaded) are flow-aligned: multiplied by sign(u_slip). Wide, two-signed inputs are on
symmetric-log axes (linear within +-linthresh). Layout as rarefied.plotting.pairplot; scatter is rasterized inside
the SVG (axes and text stay vector). Writes <out>.svg and <out>.png.
"""

import argparse
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")

from rarefied.features import station_table as ST  # noqa: E402
from rarefied.plotting import save, use_style  # noqa: E402
from rarefied.plotting.pairplot import pairplot  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# (station_table column, axis label: name on two lines, symbol on the third, axis scale)
PARAMS = [("n_w_ninf", "Wall\ndensity\n" r"$n_w/n_\infty$", "log"),
          ("Re_D", "Reynolds\nnumber\n" r"$\mathrm{Re}_\infty$", "log"),
          ("dTdn_L_Tinf", "Normal $T$\ngradient\n" r"$(\partial T/\partial n)\,L/T_\infty$", ("symlog", 10.0)),
          ("geo_theta_c", "Centroid\nangle\n" r"$\theta_c$ [rad]", "linear"),
          ("T_gas_Tinf", "Wall gas\ntemperature\n" r"$T_g/T_\infty$", "linear"),
          ("geo_kappa_L", "Wall\ncurvature\n" r"$\kappa L$", ("symlog", 1.0)),
          ("drhodn_L_rhoinf", r"Normal $\rho$" "\ngradient\n" r"$(\partial\rho/\partial n)\,L/\rho_\infty$",
           ("symlog", 10.0)),
          ("Cf_cfd", "Skin friction\n(NS)\n" r"$C_f$", ("symlog", 0.1)),
          ("dTds_L_Tinf", "Tangential\n$T$ gradient\n" r"$(\partial T/\partial s)\,L/T_\infty$", ("symlog", 0.01)),
          ("u_slip_U", "Slip\nvelocity\n" r"$u_s/U_\infty$", "linear"),
          ("geo_r_c_L", "Centroid\ndistance\n" r"$r_c/L$", "linear"),
          ("M_inf", "Mach\nnumber\n" r"$M_\infty$", "linear")]
# tangential inputs: flip with the station tangent direction, so flow-aligned by sign(u_slip)
SIGNED = ("u_slip_U", "dutdn_L_U", "dpds_L_rhoU2", "dTds_L_Tinf", "Cf_cfd")


def load(root, keys, max_dr=10.0):
    """Training stations of the passing cases: ({key: array}, family per station, number of cases)."""
    ledger = json.load(open(root + "/ledger.json"))
    X, fam, cases = {k: [] for k in keys}, [], set()
    for case, e in sorted(ledger.items()):
        if e["status"] != "pass":
            continue
        row = dict(json.load(open(f"{root}/sparta/{case}/case.json"))["row"])
        row.setdefault("Re_D", row.get("Re_L"))
        L = float(json.load(open(f"{root}/aerof/{case}/case.json"))["ref_length"])
        cfd = json.load(open(f"{root}/aerof/{case}/cfd_stations.json"))
        tg = json.load(open(f"{root}/aerof/{case}/targets.json"))
        tgs = {t["station"]: t for t in tg["stations"]}
        for r in ST.case_rows(case, row, cfd, tg, L):
            if tgs[r["station"]]["B"]["v1_K4"]["coef_in_abs"] is None or not (r["density_ratio"] < max_dr):
                continue
            sgn = 1.0 if r["u_slip_U"] >= 0 else -1.0
            for k in X:
                X[k].append(sgn * r[k] if k in SIGNED else r[k])
            fam.append(row["family"])
            cases.add(case)
    return {k: np.array(v, float) for k, v in X.items()}, np.array(fam), len(cases)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=os.path.expandvars("$SCRATCH/air_campaign_v2"))
    ap.add_argument("--out", default=os.path.join(REPO, "docs/figures/inputs_pairplot"))
    a = ap.parse_args()

    with np.errstate(divide="ignore"):                   # log(density_ratio) of empty stations; filtered out
        X, _, n_cases = load(a.root, [k for k, _, _ in PARAMS])
    use_style()
    fig = pairplot(X, PARAMS, size=14, s=1, alpha=0.3, bins=30, rasterized=True)
    paths = save(fig, a.out)
    print("wrote %s (%d stations, %d cases)" % (", ".join(paths), len(X["M_inf"]), n_cases))


if __name__ == "__main__":
    main()
