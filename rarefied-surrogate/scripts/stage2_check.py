#!/usr/bin/env python3
"""Stage-2 physical checks for one or more case directories.

Per case: grid cells and particles at the end, the drag history (Cd per
averaging window; steady over the last flow-through?), stagnation pressure
over rho U^2 against the continuum pitot value (DSMC near Kn 0.01 should be
close to it; free-molecular gives more), and Kn_cell = lambda / h of the gas
cells near the wall -- the station zone needs Kn_cell >= 2.

    python3 scripts/stage2_check.py $SCRATCH/argon_cylinder_m10/kn*
"""

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from rarefied.sparta import stage2, stations as S_  # noqa: E402


def check(d, gas_name=None):
    row = json.load(open(os.path.join(d, "case.json")))["row"]
    g = json.load(open(os.path.join(d, "case_gas.json")))
    from importlib import import_module
    gas = import_module("rarefied.flow." + (gas_name or g.get("gas", "argon")))
    U, rho, L = row["U_inf"], row["rho_inf"], row["L_m"]
    q = 0.5 * rho * U ** 2 * L
    o = os.path.join(d, "out", "stage2")
    f = np.loadtxt(os.path.join(o, "forces.dat"), skiprows=1, ndmin=2)
    cd = f[:, 2] / q
    n4 = max(1, len(cd) // 4)
    print("%s: %d windows; Cd last %.3f, mean of last quarter %.3f +- %.3f, first-to-last-quarter drift %+.1f %%; "
          "particles %.3g" % (os.path.basename(d), len(cd), cd[-1], cd[-n4:].mean(), cd[-n4:].std(),
                             100 * (cd[-n4:].mean() / cd[-2 * n4:-n4].mean() - 1) if len(cd) >= 2 * n4 else np.nan,
                             f[-1, 4]))
    print("    Cd history: " + " ".join("%.3f" % c for c in cd))
    s = np.loadtxt(sorted(glob.glob(os.path.join(o, "surf.*.dump")))[-1], skiprows=9)
    s = s[np.argsort(s[:, 0])]
    P = stage2.read_surf(os.path.join(d, g["surf"]))
    # pitot check only where the wall faces the flow head-on (normal within 5 deg of upstream);
    # a sharp leading edge (attached oblique shock) has no such segments and no pitot reference
    i = S_.stagnation_segments(P, max_angle_deg=5.0)
    pit = gas.pitot_pressure_ratio(row["mach"]) / (gas.GAMMA * row["mach"] ** 2)
    if len(i):
        print("    p_stag / (rho U^2) %.3f over %d face-on segments (continuum pitot %.3f, ratio %.3f)"
              % (s[i, 7].mean() / (rho * U ** 2), len(i), pit, s[i, 7].mean() / (rho * U ** 2) / pit))
    else:
        print("    p_stag: no wall segment faces the flow within 5 deg (sharp leading edge); pitot check skipped")
    G = stage2.read_dump(sorted(glob.glob(os.path.join(o, "grid.*.dump")))[-1])
    gasc = (G["nrho"] > 0) & (G["lam"] < 1e19) & (G["knall"] > 0)
    dist = stage2.wall_distance(G["xc"], G["yc"], P)
    sz = json.load(open(os.path.join(d, "stage2_sizing.json")))
    for w, tag in ((sz["lam_ref_m"], "lambda_ref"), (0.05 * L, "0.05 L")):
        m = gasc & (dist <= w)
        kc = G["knall"][m]
        print("    Kn_cell within %-10s (%.3g m, %6d cells): p5 %.2f  median %.2f  frac >= 2: %.2f"
              % (tag, w, m.sum(), np.percentile(kc, 5), np.median(kc), (kc >= 2).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cases", nargs="+")
    ap.add_argument("--gas", default=None, help="flow module (default: the case's case_gas.json gas)")
    a = ap.parse_args()
    for d in a.cases:
        check(d, a.gas)


if __name__ == "__main__":
    main()
