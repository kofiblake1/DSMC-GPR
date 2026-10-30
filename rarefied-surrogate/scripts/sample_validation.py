#!/usr/bin/env python3
"""The air validation set (DECISIONS M19): 10 cases on 10 shapes plus the reference air cylinder.

Writes <out>/manifest.csv (same columns as the campaign manifest, plus `set` and `role`) and
<out>/campaign.json. See rarefied.campaign.validation_set.

    python3 scripts/sample_validation.py --out config/campaigns/air_validation_v1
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
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261030)
    a = ap.parse_args()
    rows = campaign.validation_set(a.n, a.seed)
    meta = {"n": a.n, "seed": a.seed, "ranges": campaign.RANGES, "rules": campaign.RULES,
            "shape_pools": list(campaign.DEFAULT_POOLS), "decision": "DECISIONS M19",
            "gas": "non-reacting N2/O2 (0.79/0.21), SPARTA air.species/air.vss; freestream rho, T from USSA 1976"}
    path = campaign.write(rows, a.out, meta)
    print("wrote %s" % path)
    print("%-26s %-22s %6s %6s %7s %6s %6s %8s %8s %7s %7s %6s" % ("case", "role", "Kn", "Mach", "alt km", "Tw",
          "rot", "L [m]", "ff [L]", "AF nod", "DSMC chUB", "AF np"))
    for r in rows:
        print("%-26s %-22s %6.3g %6.3g %7.1f %6.0f %6.0f %8.3g %8.3g %6.0fk %7.0f %6d" % (
            r["case"], r["role"][:22], r["kn"], r["mach"], r["altitude_km"], r["T_wall_K"], r["rotation_deg"],
            r["L_m"], r["aerof_farfield_L"], r["aerof_nodes_est"] / 1e3, r["core_hours_dsmc_ub"],
            r["aerof_nparts_est"]))
    ch = np.array([r["core_hours_dsmc_ub"] for r in rows])
    print("DSMC estimate total %.0f core-hours (stage 1 %.0f, stage 2 %.0f, stage 3 %.0f)" % (
        ch.sum(), sum(r["core_hours_stage1"] for r in rows), sum(r["core_hours_stage2_ub"] for r in rows),
        sum(r["core_hours_stage3_ub"] for r in rows)))


if __name__ == "__main__":
    main()
