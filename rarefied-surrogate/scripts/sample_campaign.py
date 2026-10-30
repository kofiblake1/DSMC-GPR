#!/usr/bin/env python3
"""Sample a DSMC/CFD campaign: (Mach, altitude, Kn, T_wall) points paired with shapes.

Writes <out>/manifest.csv (one row per case: freestream, size, DSMC grid /
time step / run-length / cost estimates) and <out>/campaign.json (ranges,
rules, seed, shape pools). See rarefied/campaign.py for every rule.

    source env.sh
    python3 scripts/sample_campaign.py --out config/campaigns/air_m5-10_80-120km_kn0.01-5_tw500-2500
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from rarefied import campaign  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261016)
    ap.add_argument("--mach", type=float, nargs=2, default=campaign.RANGES["mach"])
    ap.add_argument("--altitude-km", type=float, nargs=2, default=campaign.RANGES["altitude_km"])
    ap.add_argument("--kn", type=float, nargs=2, default=campaign.RANGES["kn"])
    ap.add_argument("--t-wall", type=float, nargs=2, default=campaign.RANGES["t_wall_K"])
    ap.add_argument("--pool", nargs="+", default=list(campaign.DEFAULT_POOLS),
                    help="my_shapes manifest.csv files to draw shapes from")
    a = ap.parse_args()

    ranges = {"mach": tuple(a.mach), "altitude_km": tuple(a.altitude_km), "kn": tuple(a.kn),
              "t_wall_K": tuple(a.t_wall)}
    rows = campaign.build(a.n, a.seed, a.pool, ranges, campaign.RULES)
    meta = {"n": a.n, "seed": a.seed, "ranges": ranges, "log_sampled": campaign.LOG_SAMPLED,
            "rules": campaign.RULES, "shape_pools": a.pool,
            "gas": "non-reacting N2/O2 (0.79/0.21), SPARTA air.species/air.vss; "
                   "freestream rho, T from USSA 1976"}
    path = campaign.write(rows, a.out, meta)

    def col(k):
        return np.array([r[k] for r in rows], float)
    print("wrote %s (%d cases)" % (path, len(rows)))
    for k, fmt in (("cells_stage1", "%.3g"), ("steps_stage1", "%.0f"), ("dt_s", "%.3g"),
                   ("particles_stage1", "%.3g"), ("core_hours_stage1", "%.3g"),
                   ("transit_cells_per_step", "%.2f"), ("cells_stage2_upper_bound", "%.3g"),
                   ("Re_L", "%.3g"), ("aerof_dn_m", "%.3g"), ("aerof_bl_layers", "%.0f")):
        v = col(k)
        print("  %-26s min %s  median %s  max %s  total %s"
              % (k, fmt % v.min(), fmt % np.median(v), fmt % v.max(), fmt % v.sum()))


if __name__ == "__main__":
    main()
