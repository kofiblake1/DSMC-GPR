#!/usr/bin/env python3
"""Recompute the station validation stored in <case>/out/<set>/stations.json with the current
stations.validate (e.g. after the 2026-11-03 built-delta metric), for cases whose station geometry is
unchanged: the stations are rebuilt with stations.build and must match the stored segments exactly.

    python3 scripts/revalidate_stations.py <sparta_case> [...] [--set stage3_00_thin]
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from rarefied.sparta import stage2, stations as S_  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cases", nargs="+")
    ap.add_argument("--set", default="stage3_00_thin")
    a = ap.parse_args()
    for D in a.cases:
        p = os.path.join(D, "out", a.set, "stations.json")
        m = json.load(open(p))
        P = stage2.read_surf(os.path.join(D, json.load(open(os.path.join(D, "case_gas.json")))["surf"]))
        d = np.array(m["delta_m"])
        st = S_.build(P, d, offset=m.get("offset", 0.0))
        if len(st) != len(m["stations"]) or any(list(x["segs"]) != y["segs"] for x, y in zip(st, m["stations"])):
            print("%s: station geometry changed -- rerun stage 3 instead" % os.path.basename(D)); continue
        old = m["validation"]
        m["validation"] = S_.validate(P, d, st)
        m["validation_note"] = "recomputed 2026-11-03 (built-delta metric)"
        json.dump(m, open(p + ".tmp", "w"), indent=1); os.replace(p + ".tmp", p)
        print("%s: max dist/delta %.3f -> %.3f, min coverage %.3f -> %.3f" % (
            os.path.basename(D), max(x["max_dist_over_delta"] for x in old), max(x["max_dist_over_delta"] for x in m["validation"]),
            min(x["band_coverage"] for x in old), min(x["band_coverage"] for x in m["validation"])))


if __name__ == "__main__":
    main()
