#!/usr/bin/env python3
"""Handoff section 8.1: surface C_P, C_F, C_H vs Phi, drag/length, peak heating.

Consumes a converged AERO-F run. Expects `sower -fluid -merge` to have already
written the nodal fields to ASCII xpost -- scripts/postpro_aerof.sh does that:

    SIM=<case> FIELDS="Pressure Temperature Velocity HeatFluxPerUnitSurface" \
        ./scripts/postpro_aerof.sh <case_root>

Then:

    source env.sh
    python3 scripts/extract_surface.py --case config/cases/argon_cylinder_kn0p002.yaml \
        --root $SCRATCH/argon_cylinder_kn0p002

Writes <root>/surface/<case>.csv (per wall face) and .../summary.txt, and prints
the section-9 comparison. That comparison INTERPRETS rather than diffs: peak
heating is expected to land ~6% below Lofthouse's CFD number because of the
fitted-Sutherland transport offset, and landing exactly on it is a symptom, not
a success.
"""

import argparse
import os
import sys

import numpy as np

from rarefied.aerof import mshio, surface, geo
from rarefied.geometry import curves

FIELDS = ("Pressure", "Temperature", "Velocity", "HeatFluxPerUnitSurface")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", required=True, help="config/cases/*.yaml")
    ap.add_argument("--root", required=True, help="the prepared case root")
    ap.add_argument("--sim", default=None, help="simulations/<sim>; default the case name")
    ap.add_argument("--mesh", default=None, help="override the .msh path")
    args = ap.parse_args(argv)

    import yaml
    cfg = yaml.safe_load(open(args.case))
    name = cfg["name"]
    sim = args.sim or name
    post = os.path.join(args.root, "simulations", sim, "postpro")

    # The DECK is what ran, not the config. Hand-edited solver exploration
    # routinely changes Mach in the deck, and normalising with the config's
    # q_inf would silently scale every coefficient by (M_cfg/M_deck)^2 -- a
    # factor of 44 in the first real run, which made C_P max look like 0.03
    # instead of 1.4 and then "diagnosed" it as under-resolved. So reconcile.
    deck = os.path.join(args.root, "simulations", sim, "FluidFile")
    if os.path.exists(deck):
        cfg["flow"] = surface.reconcile_flow_with_deck(cfg["flow"], deck)

    mesh_path = args.mesh or os.path.join(args.root, name, "%s.msh" % name)
    if not os.path.exists(mesh_path):
        sys.exit("no mesh at %s (pass --mesh)" % mesh_path)

    fields, missing = {}, []
    for f in FIELDS:
        p = os.path.join(post, "%s.xpost" % f)
        if os.path.exists(p):
            fields[f], _hdr = surface.read_xpost(p)
        else:
            missing.append(f)
    if missing:
        sys.exit("missing merged fields in %s: %s\nRun postpro_aerof.sh with "
                 "FIELDS=\"%s\" first." % (post, missing, " ".join(FIELDS)))

    mesh = mshio.read_msh22(mesh_path)
    g = cfg["geometry"]
    curve, _m = curves.prepare(curves.circle(g["diameter"], g["n_surf"]),
                               g["n_surf"])
    m = cfg["mesh"]
    params = geo.MeshParams(
        farfield_factor=m["farfield_factor"], thickness_factor=m["thickness_factor"],
        size_max_factor=m["size_max_factor"], size_min_factor=m["size_min_factor"],
        growth_rate=m["growth_rate"], reference_diameter=m["reference_diameter"],
        extrude_axis=m["extrude_axis"], n_station=g.get("n_station", 0),
        farfield_topology=m.get("farfield_topology", "circle"),
        n_radial=m.get("n_radial", 0), dn=m.get("dn", 0.0),
        growth=m.get("growth", 0.0))
    resolved = params.resolve(curve)
    resolved["ogrid"] = params.resolve_ogrid(curve, resolved["farfield_radius"])

    res = surface.extract(mesh, curve, resolved, fields, cfg["flow"])
    txt = surface.report(res, cfg["flow"], cfg.get("targets"))

    out_dir = os.path.join(args.root, "surface")
    os.makedirs(out_dir, exist_ok=True)
    order = np.argsort(res["phi"])
    cols = ["phi_deg", "cp", "cf"] + (["ch", "q_wall"] if "ch" in res else [])
    data = [res["phi"], res["cp"], res["cf"]] + \
           ([res["ch"], res["q_wall"]] if "ch" in res else [])
    csv = os.path.join(out_dir, "%s.csv" % name)
    np.savetxt(csv, np.column_stack([d[order] for d in data]),
               delimiter=",", header=",".join(cols), comments="")
    with open(os.path.join(out_dir, "summary.txt"), "w") as f:
        f.write(txt + "\n")

    print(txt)
    print()
    print("per-face distributions: %s" % csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
