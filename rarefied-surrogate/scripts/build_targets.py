#!/usr/bin/env python3
"""CFD station extraction + Hermite targets (both modalities) for one argon case.

    python3 scripts/build_targets.py --kn kn0p01 --postpro-tag converged

Writes <aerof_root>/cfd_stations.json, cfd_wall_nodes.npz and
<aerof_root>/targets.json, and prints how well the coefficients reproduce the
histogram's own moments (the quantity they are judged on) and how the CFD base
compares with the DSMC station (density ratio, temperature).
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from rarefied.aerof import stations as CS  # noqa: E402
from rarefied.moments import targets as TG  # noqa: E402

SCR = os.environ.get("SCRATCH", "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kn", required=True)
    ap.add_argument("--sparta-root", default=os.path.join(SCR, "argon_cylinder_m10"))
    ap.add_argument("--aerof-root", default=os.path.join(SCR, "argon_cylinder_m10_aerof"))
    ap.add_argument("--postpro-tag", default=None, help="snapshot dir under simulations/<sim>/ (default: postpro)")
    ap.add_argument("--station-set", default="stage3_00_thin")
    a = ap.parse_args()
    R = os.path.join(a.aerof_root, a.kn)
    S = os.path.join(a.sparta_root, a.kn)
    sim = "argon_m10_" + a.kn
    pp = os.path.join(R, "simulations", sim, a.postpro_tag, "postpro") if a.postpro_tag else None
    res, _ = CS.extract(R, sim, S, station_set=a.station_set, postpro=pp)
    rows = TG.build(S, os.path.join(R, "cfd_stations.json"), station_set=a.station_set)
    with open(os.path.join(R, "targets.json"), "w") as f:
        json.dump({"kn": a.kn, "station_set": a.station_set, "stations": rows}, f)
    # checks: moments reproduced vs the histogram's own (windward = wall faces the flow, corners
    # excluded; any shape), % of peak
    cst = {c["station"]: c for c in res["stations"]}
    wind = np.array([cst[r["station"]]["geo_alpha"] >= -1e-9 and not cst[r["station"]].get("corner", False)
                     for r in rows])
    keys = sorted(rows[0]["A"])
    print("%s: %d stations; density ratio rho_dsmc/rho_cfd windward %.3f-%.3f" % (
        a.kn, len(rows), min(r["density_ratio"] for r, w in zip(rows, wind) if w),
        max(r["density_ratio"] for r, w in zip(rows, wind) if w)))
    for mod in ("A", "B"):
        for key in keys:
            line = []
            for q in ("pn", "pt", "e") + (("Gin",) if mod == "B" else ()):
                h = np.array([r["hist_moments"][q] for r in rows]); v = np.array([r[mod][key]["moments"][q] for r in rows])
                line.append("%s %6.3f%%" % (q, 100 * np.max(np.abs(v - h)[wind]) / np.max(np.abs(h))))
            print("  (%s) %-8s " % (mod, key) + "  ".join(line))


if __name__ == "__main__":
    main()
