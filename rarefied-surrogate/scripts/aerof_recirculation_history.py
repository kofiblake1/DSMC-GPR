#!/usr/bin/env python3
"""Test L (docs/handoffs/aerof_base_drain_next_experiments.md §3.1): per output step of an
AERO-F run, the base min density, the min u_x on the downstream axis for r in [D/2, 5D], and the
area of {u_x < 0} inside the base region (z = 0 plane). Streams the merged xpost files, so every
output step is read once.

Question for Kn 0.1: does the partial refill of the base coincide with a recirculation zone forming?

    python3 scripts/aerof_recirculation_history.py <case_root> <sim> --postpro <dir> [--out hist.json]
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from rarefied.aerof import base_diag as B  # noqa: E402
from rarefied.aerof import stations as CS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("sim")
    ap.add_argument("--postpro", required=True)
    ap.add_argument("--D", type=float, default=0.3048)
    ap.add_argument("--n-axis", type=int, default=400)
    ap.add_argument("--out")
    a = ap.parse_args()
    case, flow = B.case_info(a.root)
    rinf = flow["density"]
    ids, xy, tris, _ = B.plane(a.root, a.sim)
    base = B.base_mask(xy, a.D)
    cen = xy[tris].mean(1)
    tb = B.base_mask(cen, a.D)
    area = B.tri_areas(xy, tris)
    xs = np.linspace(0.5 * a.D * 1.001, 5 * a.D, a.n_axis)
    axis = np.column_stack((xs, np.zeros_like(xs)))
    pf = CS.PlaneField(xy, tris, {})
    rows = []
    print("%4s %12s %12s %12s %14s" % ("out", "base_min", "min_ux_axis", "x/D at min", "A(ux<0)/D^2"))
    for k, (rho, V) in enumerate(zip(CS.iter_xpost(os.path.join(a.postpro, "Density.xpost")),
                                     CS.iter_xpost(os.path.join(a.postpro, "Velocity.xpost")))):
        rho, ux = rho[ids], V[ids, 0]
        pf.f = {"ux": ux}
        uax = pf.interp(axis, ("ux",))["ux"]
        i = int(np.nanargmin(uax))
        neg = tb & (ux[tris].mean(1) < 0)
        row = {"out": k, "base_min_rho_over_rinf": float(rho[base].min() / rinf),
               "min_ux_axis": float(uax[i]), "x_over_D_at_min": float(xs[i] / a.D),
               "area_ux_neg_over_D2": float(area[neg].sum() / a.D ** 2)}
        rows.append(row)
        print("%4d %12.3e %12.2f %12.2f %14.4e" % (k, row["base_min_rho_over_rinf"], row["min_ux_axis"],
                                                     row["x_over_D_at_min"], row["area_ux_neg_over_D2"]), flush=True)
    if a.out:
        json.dump({"root": a.root, "postpro": a.postpro, "rows": rows,
                   "note": "output k >= 8 is step 2 when results/ holds step-1 outputs first"},
                  open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
