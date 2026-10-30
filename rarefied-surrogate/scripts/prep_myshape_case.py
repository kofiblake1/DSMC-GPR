#!/usr/bin/env python3
"""Build ready-to-run DSMC + CFD case folders for my_shapes dataset shapes.

For each shape name in scripts/my_shapes/dataset/manifest.csv, this script:

  1. rebuilds the shape from its manifest row and scales it so its largest
     extent is --size (default 0.3048 m, the argon-cylinder diameter);
  2. meshes it with the hybrid boundary-layer extrusion (blmesh), then runs
     gmsh2top, the full-band ABL strip (structtop + AERO-S), mpmetis and sower;
  3. lays the case out exactly like $SCRATCH/rs_argon_run24:

    <root>/<name>/
      <name>/                  mesh pipeline output (.curve .msh .top _struct_nd.top
                               .leading_edge.txt .quality.txt .png .record.json ...)
      sources/                 <name>.top, <name>.top.dec.N
      data/                    fluidmodel.*  (sower -cpu 1 -cpu 2 -cpu N)
      simulations/<name>/      FluidFileABL (step 1), FluidFileABL2 (step 2),
                               results/ references/ postpro/
      sparta/                  <name>.surf, <name>_region_metadata.txt, in.sparta,
                               argon.species, argon.vhs, run_sparta.sbatch
      run_step1.sbatch, run_step2.sbatch, submit_aerof.sh, postpro.sh, case.json, README.txt

Nothing is submitted. Run, from this subtree:

    source env.sh
    python3 scripts/prep_myshape_case.py naca4_14 superellipse_5 \\
        --root $SCRATCH/myshapes_run01 --nparts 24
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

from rarefied.aerof import fluidfile_abl, geo, pipeline           # noqa: E402
from rarefied.aerof.partition import SOWER                         # noqa: E402
from rarefied.geometry import my_shapes_bridge                     # noqa: E402
from rarefied.sparta import deck as sparta_deck                    # noqa: E402

AEROF = "/home/groups/cfarhat/bin/aerof2"
AEROF_MODULES = "ml devel math; ml gcc/9.1.0 openmpi/4.0.3 imkl/2019"
SPARTA = os.path.expanduser("~/sparta-20Jan2025/src/spa_mpi")
SPARTA_MODULES = "ml openmpi/4.1.2 libpng"


def sbatch(path, job, partition, ntasks, time, body, log, cores_per_node=24):
    """Whole nodes: -N ceil(ntasks / cores_per_node), --ntasks-per-node."""
    nodes = -(-ntasks // cores_per_node)
    with open(path, "w") as f:
        f.write("#!/bin/bash\n"
                "#SBATCH -J %s\n#SBATCH -p %s\n#SBATCH -N %d\n#SBATCH -n %d\n"
                "#SBATCH --ntasks-per-node=%d\n"
                "#SBATCH --time=%s\n#SBATCH -o %s\n\n"
                % (job, partition, nodes, ntasks, min(ntasks, cores_per_node), time, log))
        f.write(body)
    os.chmod(path, 0o755)


def build_case(name, a):
    root = os.path.join(os.path.abspath(a.root), name)
    meshdir = os.path.join(root, name)
    sim = os.path.join(root, "simulations", name)
    for d in ("sources", "data", "logs", "sparta",
              os.path.join("simulations", name, "results"),
              os.path.join("simulations", name, "references"),
              os.path.join("simulations", name, "postpro")):
        os.makedirs(os.path.join(root, d), exist_ok=True)

    # -- 1. shape --------------------------------------------------------------
    X, sinfo = my_shapes_bridge.from_manifest(name, a.manifest, size=a.size,
                                              n_out=a.n_surf, curv_weight=a.curv_weight)
    if sinfo["self_intersection"]:
        raise RuntimeError("%s self-intersects" % name)

    # -- 2. mesh pipeline ------------------------------------------------------
    p = geo.MeshParams(farfield_topology="extrude", farfield_factor=a.farfield_factor,
                       thickness_factor=a.thickness_factor, reference_diameter=a.size,
                       dn=a.dn, growth=a.bl_growth, bl_thickness_factor=a.bl_thickness_factor,
                       size_max_factor=a.size_max_factor, growth_rate=a.outer_growth_rate,
                       refine_dist_factor=a.refine_dist_factor, n_station=a.n_station)
    rec = pipeline.run_case(
        name, X, meshdir, len(X), params=p, nparts=a.nparts, make_vtu=not a.no_vtu,
        resample_curve=False, min_seg_frac=a.min_seg_frac,
        min_concave_radius=sinfo["min_concave_radius_m"],
        struct_top=True, struct_n_wall=0, struct_ref_length=a.size,
        nthreads=max(1, min(a.nparts, len(os.sched_getaffinity(0)))),
        provenance={"shape": sinfo})
    if not rec["ok"]:
        raise RuntimeError("%s failed at %s: %s" % (name, rec["failed_stage"], rec["problems"]))

    # -- 3. sources/ + data/ (as prep_aerof_case.sh) -----------------------------
    top = "%s.top" % name
    dec = "%s.top.dec.%d" % (name, a.nparts)
    shutil.copy(os.path.join(meshdir, top), os.path.join(root, "sources", top))
    shutil.copy(os.path.join(meshdir, dec), os.path.join(root, "sources", dec))
    cpus = sorted({1, 2, a.nparts})
    cmd = [SOWER, "-fluid", "-mesh", "sources/" + top, "-dec", "sources/" + dec]
    for c in cpus:
        cmd += ["-cpu", str(c)]
    cmd += ["-output", "data/fluidmodel", "-cluster", "1"]
    with open(os.path.join(root, "data", "sower_mesh.log"), "w") as log:
        log.write(" ".join(cmd) + "\n\n")
        log.flush()
        subprocess.run(cmd, cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True)

    # -- 4. two-step AERO-F decks --------------------------------------------------
    le = rec["leading_edge"]
    flow = dict(fluidfile_abl.RUN24_FLOW)
    decks = fluidfile_abl.write_case_decks(
        sim, name, flow, a.size, le["xyz"], le["flow_dir"],
        abl_triangleset="%s/%s_struct_nd.top" % (name, name))

    # -- 5. SPARTA -------------------------------------------------------------
    curve = np.loadtxt(os.path.join(meshdir, name + ".curve"))
    sp = sparta_deck.write_case(os.path.join(root, "sparta"), name, curve, flow, L=a.size)
    sbatch(os.path.join(root, "sparta", "run_sparta.sbatch"), name + "-dsmc",
           a.partition, a.nparts, a.time_sparta,
           "cd %s/sparta\n%s\nmpirun -np %d %s -in in.sparta > sparta.log 2>&1\n"
           % (root, SPARTA_MODULES, a.nparts, SPARTA), "%s/logs/sparta.%%j.out" % root,
           a.cores_per_node)

    # -- 6. AERO-F job scripts + postpro --------------------------------------------
    for step, deckname, t in ((1, "FluidFileABL", a.time_step1),
                              (2, "FluidFileABL2", a.time_step2)):
        sbatch(os.path.join(root, "run_step%d.sbatch" % step), "%s-abl%d" % (name, step),
               a.partition, a.nparts, t,
               "cd %s\nml purge >/dev/null 2>&1\n%s\n"
               "mpirun -np %d %s simulations/%s/%s > simulations/%s/log_step%d.out 2>&1\n"
               % (root, AEROF_MODULES, a.nparts, AEROF, name, deckname, name, step),
               "%s/logs/step%d.%%j.out" % (root, step), a.cores_per_node)
    with open(os.path.join(root, "submit_aerof.sh"), "w") as f:
        f.write("#!/bin/bash\n# Step 2 starts only if step 1 exits cleanly (afterok).\n"
                "cd %s\nj1=$(sbatch --parsable run_step1.sbatch)\n"
                "j2=$(sbatch --parsable --dependency=afterok:$j1 run_step2.sbatch)\n"
                "echo \"step1 $j1  step2 $j2 (afterok:$j1)\"\n" % root)
    os.chmod(os.path.join(root, "submit_aerof.sh"), 0o755)

    fields = "Density Pressure Mach Temperature Velocity SkinFriction PressureCoefficient HFpUS"
    with open(os.path.join(root, "postpro.sh"), "w") as f:
        f.write("""#!/bin/bash
# Merge AERO-F results -> xpost, add PPHeatFlux / PPSkinFriction, write Exodus.
# Run after step 2:  ./postpro.sh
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
( ml purge >/dev/null 2>&1; ml devel math viz >/dev/null 2>&1; ml gcc/9.1.0 netcdf/4.4.1.1 >/dev/null 2>&1
  XP=""; for f in $FIELDS PPHeatFlux PPSkinFriction; do XP="$XP postpro/$f.xpost"; done
  /home/groups/cfarhat/bin/xp2exo ../../sources/$SIM.top postpro/$SIM.exo $XP )
ls -la postpro/
""" % {"root": root, "name": name, "fields": fields, "subtree": SUBTREE})
    os.chmod(os.path.join(root, "postpro.sh"), 0o755)

    # -- 7. record + README ------------------------------------------------------
    case = {"name": name, "root": root, "shape": sinfo, "flow": flow,
            "ref_length": a.size, "nparts": a.nparts,
            "mesh": {"params": rec["mesh_params"], "bl": rec["bl"],
                     "quality": rec["quality"].get("counts"),
                     "leading_edge": le, "stations": rec["stations"]},
            "aerof_decks": decks, "sparta": {k: v for k, v in sp.items() if k != "files"},
            "sparta_files": sp["files"], "args": vars(a)}
    with open(os.path.join(root, "case.json"), "w") as f:
        json.dump(case, f, indent=1, default=str)
    b = rec["bl"]
    with open(os.path.join(root, "README.txt"), "w") as f:
        f.write("""%(name)s  --  my_shapes %(family)s, rotation %(rot).4g deg, largest extent %(size)g m
Generated by rarefied-surrogate/scripts/prep_myshape_case.py (see case.json).

Flow: Mach 10 argon, rho %(rho)g, p %(p)g, T_inf 200 K, T_wall 500 K  (run24 decks)
Mesh: %(nodes)d nodes, %(tets)d tets; BL %(nl)d layers, dn %(dn).4g m, growth %(g)g,
      thickness %(th).4g m; %(nsurf)d wall nodes; %(np)d subdomains.
      Quicklook: %(name)s/%(name)s.png

AERO-F (two-step convergence)
  ./submit_aerof.sh          # submits step 1, then step 2 with --dependency=afterok
  or by hand:  sbatch run_step1.sbatch;  (after it finishes)  sbatch run_step2.sbatch
  step 1: simulations/%(name)s/FluidFileABL   ArtificialBoundaryLayer IC, first order,
          500 its -> references/Solution.bin, Restart.data
  step 2: simulations/%(name)s/FluidFileABL2  restart; Linear + PreComputeLimiter +
          RotatedRiemann PreCompute, Exact Jacobian, up to 2000 its
  logs:   simulations/%(name)s/log_step{1,2}.out
  then:   ./postpro.sh   (sower merge, PPHeatFlux / PPSkinFriction, Exodus)

SPARTA
  cd sparta && sbatch run_sparta.sbatch      (in.sparta is a STARTING POINT: tune the
  variables at its top; Kn_inf = %(kn).3g, lambda_inf = %(mfp).3g m)
""" % {"name": name, "family": sinfo["family"], "rot": sinfo["rotation_deg"],
               "size": a.size, "rho": flow["density"], "p": flow["pressure"],
               "nodes": rec["quality"]["counts"]["nodes"],
               "tets": rec["quality"]["counts"]["tets"], "nl": b["n_layers"],
               "dn": b["dn"], "g": b["growth"], "th": b["thickness"],
               "nsurf": len(X), "np": a.nparts, "kn": sp["kn_inf"], "mfp": sp["mfp_inf"]})
    return root, rec


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("names", nargs="+", help="manifest shape names, e.g. naca4_14")
    ap.add_argument("--root", default=os.path.expandvars("$SCRATCH/myshapes_run01"))
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--size", type=float, default=0.3048, help="largest extent [m]")
    ap.add_argument("--n-surf", type=int, default=512, help="wall points")
    ap.add_argument("--curv-weight", type=float, default=0.5,
                    help="my_shapes curvature weighting of the wall spacing")
    ap.add_argument("--min-seg-frac", type=float, default=1e-6,
                    help="reject wall segments shorter than this x perimeter (duplicate-"
                         "point guard; my_shapes grading reaches ~2e-5 at sharp noses)")
    ap.add_argument("--nparts", type=int, default=24)
    ap.add_argument("--n-station", type=int, default=32)
    ap.add_argument("--dn", type=float, default=9.3305e-6, help="first BL cell [m]")
    ap.add_argument("--bl-growth", type=float, default=1.05)
    ap.add_argument("--bl-thickness-factor", type=float, default=0.05, help="x size")
    ap.add_argument("--farfield-factor", type=float, default=1.64, help="x size")
    ap.add_argument("--thickness-factor", type=float, default=0.05, help="span, x size")
    ap.add_argument("--size-max-factor", type=float, default=0.05, help="x size")
    ap.add_argument("--outer-growth-rate", type=float, default=0.1)
    ap.add_argument("--refine-dist-factor", type=float, default=0.25, help="x size")
    ap.add_argument("--partition", default="cfarhat")
    ap.add_argument("--cores-per-node", type=int, default=24,
                    help="cores per node of --partition (cfarhat: 24)")
    ap.add_argument("--time-step1", default="08:00:00")
    ap.add_argument("--time-step2", default="24:00:00")
    ap.add_argument("--time-sparta", default="2-00:00:00")
    ap.add_argument("--no-vtu", action="store_true")
    a = ap.parse_args()
    for name in a.names:
        root, rec = build_case(name, a)
        print("%-16s ok  %s   (%d nodes, %d tets, %.0f s)"
              % (name, root, rec["quality"]["counts"]["nodes"],
                 rec["quality"]["counts"]["tets"], rec["timings"]["total"]))


if __name__ == "__main__":
    main()
