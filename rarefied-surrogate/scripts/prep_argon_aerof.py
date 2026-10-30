#!/usr/bin/env python3
"""AERO-F case folders for the Mach 10 argon-cylinder validation, on the SAME
wall and freestream as the SPARTA cases of scripts/prep_argon_cylinder.py.

For each Kn the wall is the SPARTA surface polyline itself (300 points,
clockwise from +x; <sparta_root>/<kn>/<kn>.surf), so wall segment i is the
same object in both solvers and the DSMC stations map onto the CFD mesh
exactly. Freestream from the SPARTA case's case.json row:
  rho = n m (m = 6.63e-26 kg, SPARTA's ar.species), T 200 K, Mach 10,
  R = k_B / m, p = rho R T, T_wall 500 K.
Transport: the two-constant Sutherland fit to the VHS law SPARTA uses
(omega 0.734, mu_ref 5.07e-5 Pa s at 1000 K; config/cases/argon_cylinder_*.yaml),
NOT run24's room-temperature constants, so CFD and DSMC transport agree.
First BL cell dn = blmesh.first_cell_for(D, Re_D); the farfield radius grows
at Kn >= 1, where the viscous shock layer is wide.

Mesh, ABL strip, partitioning and the two-step ABL decks follow
scripts/prep_myshape_case.py (run24 settings). Nothing is submitted; inside an
allocation run `run_steps.sh` in each case root.

    python3 scripts/prep_argon_aerof.py --sparta-root $SCRATCH/argon_cylinder_m10 \
        --root $SCRATCH/argon_cylinder_m10_aerof --nparts 24
"""

import argparse
import json
import os
import shutil
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SUBTREE = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(SUBTREE, "src"))
sys.path.insert(0, HERE)

from rarefied.aerof import blmesh, fluidfile_abl, geo, pipeline      # noqa: E402
from rarefied.aerof.partition import SOWER                             # noqa: E402
from rarefied.flow import argon                                        # noqa: E402
from rarefied.sparta import stage2                                     # noqa: E402
from prep_myshape_case import AEROF, AEROF_MODULES                     # noqa: E402

D = 0.3048
SUTHERLAND = (2.235e-06, 275.0)     # fit to VHS argon (config/cases/argon_cylinder_*.yaml)
FARFIELD = {"kn0p01": 1.64, "kn0p1": 2.5, "kn0p25": 8.0, "kn1": 25.0, "kn5": 5.0, "kn10": 5.0}  # minimum outer radius / D
# kn0p25: the Lofthouse/Boyd/Wright benchmark (round-3 test R; no SPARTA run, freestream from a stub row)
# Kn 1: 25 D, not 8 lambda_inf (= 7.4 D): at 7.4 D the diffuse, still-forming shock layer left through the
# lateral/downstream boundary (T/T_inf up to 8, p/p_inf up to 12 on the boundary) and an asymmetric,
# boundary-driven disturbance grew there (top/bottom T mismatch > 20 % at the boundary, 0.2 % near the body).
# Transitional Kn needs a lateral/downstream allowance beyond the upstream reach; 25 D ~ what works at Kn 5.
FARFIELD_MFP = 8.0          # ... and at least this many lambda_inf: at Kn >= 1 the diffuse NS compression
                            # reaches ~4 lambda_inf upstream (Kn 1, 5 D domain: 1.15 m = 4.1 lambda_inf;
                            # Kn 5/10 ran into the 5 D boundary), so 8 lambda_inf is twice that reach
SIZE_MAX_MFP = 1.0 / 20.0   # far-field cells may coarsen to lambda_inf / 20 (gradients there span ~lambda_inf)
SIZE_MAX_MIN = {"kn1": 0.15}  # ... and per case at least this x D (Kn 1's 25 D domain at 0.05 D would be ~1e6 cells)


def farfield_factor(kn, lam):
    return max(FARFIELD[kn], FARFIELD_MFP * lam / D)


def size_max_factor(lam, base, kn=None):
    return max(base, SIZE_MAX_MFP * lam / D, SIZE_MAX_MIN.get(kn, 0.0))


def flow_for(row):
    rho, T = float(row["rho_inf"]), float(row["T_inf_K"])
    return {"gas": "argon", "mach": 10.0, "alpha": 0, "beta": 0,
            "density": rho, "pressure": rho * argon.R * T, "temperature": T,
            "wall_temperature": float(row["T_wall_K"]),
            "gamma": argon.GAMMA, "gas_constant": argon.R, "prandtl": 0.67,
            "sutherland_constant": SUTHERLAND[0], "sutherland_reference_temperature": SUTHERLAND[1]}


def retag_symmetry(top):
    """Rename the z-plane groups 'Elements SlipFixed_N' -> 'Elements Symmetry_N' in a .top (in place)."""
    n, tmp = 0, top + ".tmp"
    with open(top) as fi, open(tmp, "w") as fo:
        for line in fi:
            if line.startswith("Elements SlipFixed_"):
                line = line.replace("Elements SlipFixed_", "Elements Symmetry_"); n += 1
            fo.write(line)
    os.replace(tmp, top)
    return n


def build(kn, a):
    sp = os.path.join(a.sparta_root, kn)
    row = json.load(open(os.path.join(sp, "case.json")))["row"]
    name = "argon_m10_" + kn
    root = os.path.join(os.path.abspath(a.root), kn + a.suffix)
    meshdir = os.path.join(root, name)
    sim = os.path.join(root, "simulations", name)
    for d in ("sources", "data", "logs", os.path.join("simulations", name, "results"),
              os.path.join("simulations", name, "references"), os.path.join("simulations", name, "postpro")):
        os.makedirs(os.path.join(root, d), exist_ok=True)

    X = stage2.read_surf(os.path.join(sp, kn + ".surf"))             # the SPARTA wall, 300 points
    dn = blmesh.first_cell_for(D, float(row["Re_D"]))
    lam = float(row["mfp_inf_m"])
    ff, smax = farfield_factor(kn, lam), size_max_factor(lam, a.size_max_factor, kn)
    p = geo.MeshParams(farfield_topology="extrude", farfield_factor=ff,
                       thickness_factor=0.05, reference_diameter=D, dn=dn, growth=a.bl_growth,
                       bl_thickness_factor=a.bl_thickness_factor, size_max_factor=smax,
                       growth_rate=a.outer_growth_rate, refine_dist_factor=a.refine_dist_factor, n_station=0,
                       refine_box=(tuple(a.refine_box) + (tuple(a.refine_law) if a.refine_law else ()))
                       if a.refine_box else ())
    rec = pipeline.run_case(name, X, meshdir, len(X), params=p, nparts=a.nparts, make_vtu=not a.no_vtu,
                            resample_curve=False, min_seg_frac=1e-6, min_concave_radius=None,
                            struct_top=True, struct_n_wall=0, struct_ref_length=D,
                            nthreads=max(1, min(a.nparts, len(os.sched_getaffinity(0)))),
                            provenance={"sparta_case": sp})
    if not rec["ok"]:
        raise RuntimeError("%s failed at %s: %s" % (name, rec["failed_stage"], rec["problems"]))
    # the mesh wall must be the SPARTA wall
    Xm = np.loadtxt(os.path.join(meshdir, name + ".curve"))[:, :2]
    err = np.abs(Xm - X).max() if Xm.shape == X.shape else np.inf
    if err > 1e-9:
        raise RuntimeError("%s: mesh wall differs from the SPARTA wall (max %.3g m)" % (name, err))

    top, dec = "%s.top" % name, "%s.top.dec.%d" % (name, a.nparts)
    shutil.copy(os.path.join(meshdir, top), os.path.join(root, "sources", top))
    if a.symmetry_planes:
        # z planes named Symmetry_N: sower gives them code 6 = AERO-F BC_POROUS_WALL_FIXED (not symmetry, 11)
        n_re = retag_symmetry(os.path.join(root, "sources", top))
        if n_re != 2:
            raise RuntimeError("%s: expected 2 SlipFixed z-plane groups, retagged %d" % (name, n_re))
    shutil.copy(os.path.join(meshdir, dec), os.path.join(root, "sources", dec))
    cmd = [SOWER, "-fluid", "-mesh", "sources/" + top, "-dec", "sources/" + dec]
    for c in sorted({1, 2, a.nparts}):
        cmd += ["-cpu", str(c)]
    cmd += ["-output", "data/fluidmodel", "-cluster", "1"]
    with open(os.path.join(root, "data", "sower_mesh.log"), "w") as log:
        log.write(" ".join(cmd) + "\n\n"); log.flush()
        subprocess.run(cmd, cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True)

    flow = flow_for(row)
    le = rec["leading_edge"]
    decks = fluidfile_abl.write_case_decks(sim, name, flow, D, le["xyz"], le["flow_dir"],
                                           abl_triangleset="%s/%s_struct_nd.top" % (name, name))
    if a.cfl2_max is not None:
        # step 2's CFL ceiling (run24: 1000) -- too aggressive for the diffuse high-Kn solutions
        d2 = os.path.join(sim, "FluidFileABL2")
        t = open(d2).read()
        old = "    CflMax = 100;   // recipe (run24: 1000, which limit-cycles at Kn 0.1 and bursts at the farfield at Kn 1)"
        if t.count(old) != 1:
            raise RuntimeError("%s: expected exactly one '%s' in FluidFileABL2" % (name, old.strip()))
        t = t.replace(old, "    CflMax = %g;   // prep_argon_aerof --cfl2-max (template recipe: 100; run24: 1000)"
                      % a.cfl2_max)
        open(d2, "w").write(t)

    # inside an allocation: both steps, step 2 only if step 1 succeeds; HOSTS=node:24 optional
    with open(os.path.join(root, "run_steps.sh"), "w") as f:
        f.write("#!/bin/bash\n# Two-step ABL run inside an allocation. Optional: HOSTS=<node>:<n>\n"
                "set -e\ncd %s\nml purge >/dev/null 2>&1\n%s\nH=${HOSTS:+--host $HOSTS}\n"
                "mpirun -np %d $H %s simulations/%s/FluidFileABL > simulations/%s/log_step1.out 2>&1\n"
                "mpirun -np %d $H %s simulations/%s/FluidFileABL2 > simulations/%s/log_step2.out 2>&1\n"
                % (root, AEROF_MODULES, a.nparts, AEROF, name, name, a.nparts, AEROF, name, name))
    os.chmod(os.path.join(root, "run_steps.sh"), 0o755)
    fields = "Density Pressure Mach Temperature Velocity SkinFriction PressureCoefficient HFpUS"
    with open(os.path.join(root, "postpro.sh"), "w") as f:
        f.write("""#!/bin/bash
# Merge AERO-F results -> xpost, then PPHeatFlux / PPSkinFriction. Run after step 2.
set -euo pipefail
ROOT=%(root)s
SIM=%(name)s
FIELDS="${FIELDS:-%(fields)s}"
cd "$ROOT/simulations/$SIM"
mkdir -p postpro
( ml purge >/dev/null 2>&1; ml devel math viz >/dev/null 2>&1; ml gcc/9.1.0 netcdf/4.4.1.1 >/dev/null 2>&1
  for f in $FIELDS; do
    /home/groups/cfarhat/bin/sower -fluid -merge -con ../../data/fluidmodel.con \\
      -mesh ../../data/fluidmodel.msh -result "results/$f.bin" \\
      -output "postpro/$f" -name "$f" -quiet
  done )
( source %(subtree)s/env.sh >/dev/null 2>&1
  python3 %(subtree)s/scripts/pp_heat_flux.py --root "$ROOT" --case "$SIM"
  python3 %(subtree)s/scripts/pp_skin_friction.py --root "$ROOT" --case "$SIM" )
ls -la postpro/
""" % {"root": root, "name": name, "fields": fields, "subtree": SUBTREE})
    os.chmod(os.path.join(root, "postpro.sh"), 0o755)

    case = {"name": name, "kn": kn, "root": root, "sparta_case": sp, "row": row, "flow": flow,
            "ref_length": D, "nparts": a.nparts, "dn_m": dn, "farfield_factor": ff, "size_max_factor": smax,
            "refine_box": list(a.refine_box) if a.refine_box else None,
            "refine_law": list(a.refine_law) if a.refine_law else None, "symmetry_planes": bool(a.symmetry_planes),
            "cfl2_max": a.cfl2_max if a.cfl2_max is not None else 100,
            "mesh": {"params": rec["mesh_params"], "bl": rec["bl"], "quality": rec["quality"].get("counts"),
                     "leading_edge": le}, "wall_match_max_m": float(err), "aerof_decks": decks}
    with open(os.path.join(root, "case.json"), "w") as f:
        json.dump(case, f, indent=1, default=str)
    return root, rec, dn, ff


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sparta-root", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--kn", nargs="+", default=["kn0p01", "kn0p1", "kn1", "kn5", "kn10"])
    ap.add_argument("--nparts", type=int, default=24)
    ap.add_argument("--bl-growth", type=float, default=1.05)
    ap.add_argument("--bl-thickness-factor", type=float, default=0.05)
    ap.add_argument("--size-max-factor", type=float, default=0.05)
    ap.add_argument("--outer-growth-rate", type=float, default=0.1)
    ap.add_argument("--refine-dist-factor", type=float, default=0.25)
    ap.add_argument("--no-vtu", action="store_true")
    ap.add_argument("--cfl2-max", type=float, default=None,
                    help="override step 2's CflMax (template recipe: 100)")
    ap.add_argument("--suffix", default="", help="case root = <root>/<kn><suffix> (sim name stays argon_m10_<kn>)")
    ap.add_argument("--refine-box", type=float, nargs=5, metavar=("X0", "X1", "Y0", "Y1", "F"),
                    help="outer-mesh refinement box, bounds in D, size factor F inside (e.g. 0 3 -2.6 2.6 0.5)")
    ap.add_argument("--refine-law", type=float, nargs=3, metavar=("H0", "R0", "S"),
                    help="with --refine-box: in-box target size F*(H0 + S*(r - R0)), H0 and R0 in D")
    ap.add_argument("--symmetry-planes", action="store_true",
                    help="tag the z planes Symmetry_N instead of SlipFixed_N. WARNING: sower maps 'Symmetry' to code 6, "
                         "which AERO-F treats as BC_POROUS_WALL_FIXED, not BC_SYMMETRY (11); see geo.py docstring")
    a = ap.parse_args()
    for kn in a.kn:
        root, rec, dn, ff = build(kn, a)
        c = rec["quality"]["counts"]
        print("%-7s ok  %s  dn %.3g m  farfield %.3g D (%.2f m)  (%d nodes, %d tets, %.0f s)"
              % (kn, root, dn, ff, ff * D, c["nodes"], c["tets"], rec["timings"]["total"]), flush=True)


if __name__ == "__main__":
    main()
