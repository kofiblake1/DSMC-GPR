#!/usr/bin/env python3
"""AERO-F case folders from SPARTA cases, for any gas / shape / condition (rarefied.aerof.case_builder).

    python3 scripts/build_aerof_case.py <sparta_case_dir> [...] --root <aerof_root> [--manifest m.csv]

Each case goes to <aerof_root>/<case>/ with sources/, data/ (sower), simulations/<case>/FluidFileABL{,2}
(recipe decks), run_aerof.sbatch (cfarhat, whole nodes: step 1, step 2, postpro), postpro.sh and
case.json (row, flow, Sutherland fit and its errors, sizing). Meshing runs gmsh, AERO-S (ABL strip),
mpmetis and sower: run it inside a job, not on a login node.

--sparta-stub writes the SPARTA case first (deck_air.write_case from the manifest row: surf, species
files, in.stage1, case_gas.json, plus case.json {"row": ...}) into <sparta_root>/<case>, for cases that
have no SPARTA run yet; --cases picks manifest rows by name.
"""

import argparse
import csv
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from rarefied.aerof import case_builder as CB  # noqa: E402


def numeric_row(row):
    """Manifest row with numbers as floats (csv gives strings)."""
    out = {}
    for k, v in row.items():
        try:
            out[k] = float(v)
        except (TypeError, ValueError):
            out[k] = v
    return out


def sparta_stub(row, sparta_root):
    from rarefied.sparta import deck_air
    d = os.path.join(sparta_root, row["case"])
    if not os.path.exists(os.path.join(d, "case_gas.json")):
        deck_air.write_case(row, d, gas="air")
    p = os.path.join(d, "case.json")
    old = json.load(open(p)) if os.path.exists(p) else {}
    if not old or any(isinstance(v, str) and k not in ("case", "shape", "family", "shape_manifest", "dt_limiter",
                                                          "set", "role") for k, v in old.get("row", {}).items()):
        with open(p, "w") as f:
            json.dump({"row": numeric_row(row), "source": "build_aerof_case --sparta-stub"}, f, indent=1)
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("sparta_cases", nargs="*")
    ap.add_argument("--root", required=True, help="AERO-F root; case root = <root>/<case>")
    ap.add_argument("--manifest", default=None, help="campaign manifest (rows for cases without case.json)")
    ap.add_argument("--cases", nargs="+", default=[], help="with --sparta-stub: manifest case names")
    ap.add_argument("--sparta-stub", default=None, metavar="SPARTA_ROOT",
                    help="write SPARTA case stubs for --cases into this root first")
    ap.add_argument("--nparts", type=int, default=None, help="override the partition rule")
    ap.add_argument("--time", default="04:00:00", help="run_aerof.sbatch time limit")
    ap.add_argument("--vtu", action="store_true")
    a = ap.parse_args()
    cases = list(a.sparta_cases)
    if a.sparta_stub:
        rows = {r["case"]: r for r in csv.DictReader(open(a.manifest))}
        cases += [sparta_stub(rows[c], a.sparta_stub) for c in a.cases]
    nthreads = max(1, len(os.sched_getaffinity(0)))
    for sc in cases:
        t0 = time.time()
        name = os.path.basename(os.path.abspath(sc))
        c = CB.build(sc, os.path.join(a.root, name), manifest=a.manifest, nparts=a.nparts, time=a.time,
                     make_vtu=a.vtu, nthreads=nthreads)
        q, f = c["mesh"]["quality"], c["sutherland_fit"]
        print("%-28s ok  Kn %.3g  M %.3g  farfield %.3g L  smax %.3g L  dn %.3g m  %d nodes  %d parts  "
              "Sutherland %.4g/%.1f K (err wall-stag %.1f%%, below Tw %.1f%%)  %.0f s"
              % (name, c["kn_vhs"], c["flow"]["mach"], c["farfield_factor"], c["size_max_factor"], c["dn_m"],
                 q["nodes"], c["nparts"], f["mu0"], f["S"], 100 * f["err_above_split"],
                 100 * f["err_below_split"], time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
