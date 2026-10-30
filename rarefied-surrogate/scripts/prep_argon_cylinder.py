#!/usr/bin/env python3
"""Mach 10 argon-cylinder validation cases (Kn 0.01, 0.1, 1, 5, 10) for the
three-stage SPARTA pipeline.

The case of the earlier SpartaDistributionGenerator sweep
(~/DSMC-GPR/examples/ARGON_CYLINDER_DISTRIBUTIONS, docs/handoffs/argon_cylinder.md):
argon, T_inf 200 K, U_inf 2634.1 m/s, diffuse wall at 500 K (full
accommodation), cylinder D = 0.3048 m (12 in), 300 wall points clockwise from
(+R, 0) -- the old surface -- and 30 stations of 10 segments (12 deg) each, station
0 starting on the +x (wake) ray. Kn is the NOMINAL hard-sphere, diameter-based
value of the old runs and Lofthouse (d = 4.17e-10 m): n_inf = 4.247e18 / Kn;
grids and time steps are sized with the VHS lambda the gas actually has.

    python3 scripts/prep_argon_cylinder.py --root $SCRATCH/argon_cylinder_m10
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from rarefied import campaign  # noqa: E402
from rarefied.flow import argon  # noqa: E402
from rarefied.sparta import deck_air  # noqa: E402

D, T_INF, T_WALL, U_INF, N_SURF = 0.3048, 200.0, 500.0, 2634.1, 300
KNS = (0.01, 0.1, 1.0, 5.0, 10.0)


def row_for(kn):
    R = campaign.RULES
    n = 4.247e18 / kn
    rho = n * argon.M
    lam = argon.mfp(rho, T_INF)
    tau = argon.mct(rho, T_INF)
    h_in, h_out = campaign.cell_sizes(D, lam)
    dt = min(R["dt_mct"] * tau, R["dt_transit_cell"] * h_in / U_INF)
    up, dn, _ = campaign.margins(D, lam)
    Lx = D + up + dn
    steps = int(np.ceil(R["flowthroughs_stage1"] * Lx / (U_INF * dt)))
    tag = ("%g" % kn).replace(".", "p")
    return {"case": "kn" + tag, "kn": kn, "kn_vhs": lam / D, "mach": U_INF / argon.sound_speed(T_INF),
            "T_inf_K": T_INF, "T_wall_K": T_WALL, "U_inf": U_INF, "n_inf": n, "rho_inf": rho,
            "mfp_inf_m": lam, "mfp_hs_m": argon.hs_mfp(n), "mct_inf_s": tau, "L_m": D,
            "cell_inner_m": h_in, "cell_outer_m": h_out, "dt_s": dt, "steps_stage1": steps,
            "Re_D": rho * U_INF * D / argon.mu(T_INF)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--kn", type=float, nargs="+", default=list(KNS))
    a = ap.parse_args()
    ang = np.linspace(0, -2 * np.pi, N_SURF, endpoint=False)          # = geometry/circle.py
    curve = 0.5 * D * np.column_stack((np.cos(ang), np.sin(ang)))
    for kn in a.kn:
        row = row_for(kn)
        d = os.path.join(os.path.abspath(a.root), row["case"])
        info = deck_air.write_case(row, d, curve=curve, gas="argon", seed=12345,
                                   desc="argon cylinder D %.4g m, Mach %.4g (U %.5g m/s), T_inf %g K, "
                                        "T_wall %g K, Kn %g nominal (HS, D) / %.3g VHS"
                                        % (D, row["mach"], U_INF, T_INF, T_WALL, kn, row["kn_vhs"]))
        with open(os.path.join(d, "case.json"), "w") as f:
            json.dump({"row": row, "stage1": {k: v for k, v in info.items() if k != "in"},
                       "stations": {"n_stations": 30, "offset": 0.0,
                                    "note": "station 0 = segments 0-9 from the +x ray, clockwise"}},
                      f, indent=1)
        print("%-6s n %.3e  lam_VHS %.4g m  h_in %.3g h_out %.3g  levels %d  domain %.3gx%.3g m  "
              "dt %.3g s  steps %d" % (row["case"], row["n_inf"], row["mfp_inf_m"], info["h_inner_m"],
                                         info["h_outer_m"], info["levels"], info["domain"][1] - info["domain"][0],
                                         info["domain"][3] - info["domain"][2], row["dt_s"], info["steps"]))


if __name__ == "__main__":
    main()
