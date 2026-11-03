"""AERO-F case folder from a SPARTA case (any gas, shape and condition): readiness L3, L4.

The wall is the SPARTA surface polyline itself (<sparta case>/<surf>, clockwise from +x), so
wall segment i is the same object in both solvers and the DSMC stations map onto the CFD mesh
exactly. The freestream comes from the SPARTA case's manifest row (case.json `row`, or the
campaign manifest): rho, T_inf, Mach, T_wall, lambda_inf, L, Re_L.

Gas model (rarefied.flow.gas): perfect gas with gamma and R = k / m_mean of the DSMC gas
(air: N2/O2 0.79/0.21, gamma 1.4, R 288.3; argon: 5/3, 208.2); Prandtl 0.72 for air (Eucken
gives 0.737 for gamma 1.4), 0.67 for argon; viscosity = a two-constant Sutherland fitted per
case to the DSMC gas's VSS/VHS viscosity over the case's own range [0.9 T_inf, 1.05 T_0]
(T_0 the stagnation temperature), errors below T_wall weighted 1/2 (the wall layer sets tau_w
and q_w); the fit errors are recorded.

Sizing rules (Kn = lambda_inf / L, L = the largest body extent; fitted to the argon cylinder
runs that converged, Mach 10, Kn 0.01-10):
  * farfield radius / L  = max(1.64, min(27.1 Kn, 25), 8 Kn)
      reproduces 1.64 / 2.5 / 25 / 36.9 / 73.9 at Kn 0.01 / 0.1 / 1 / 5 / 10: the continuum
      domain at low Kn, ~27 Kn L through the transitional range (Kn 1 needed 25 L: at 7.4 L the
      diffuse shock layer left through the lateral/downstream boundary), and 8 lambda_inf (twice
      the ~4 lambda_inf upstream reach of the diffuse NS compression) at high Kn;
  * far-field cell size / L = max(0.05, Kn / 20, farfield / 160): lambda_inf / 20 resolves the
      far-field gradients; ~160 cells across the radius bounds the count of a large domain;
  * partitions = 24 x ceil(nodes / 100 000), 24 - 240 (whole cfarhat nodes; argon: 90k nodes on
      24 ranks, 0.57M on 240);
  * first BL cell dn = blmesh.first_cell_for(L, Re_L); BL thickness and growth from campaign.RULES.
Decks: the recipe templates (FluidFileABL1/2.tmpl: step 2 CflMax 100, Eps 1e-8 (L26), MaxIts 4000;
DECISIONS M14); z planes SlipFixed (M16).
"""

import csv
import json
import os
import shutil
import subprocess

import numpy as np

from rarefied import campaign as _campaign
from rarefied.aerof import blmesh, fluidfile_abl, geo, pipeline
from rarefied.aerof import partition as _partition
from rarefied.flow import gas as GAS
from rarefied.sparta import stage2

AEROF = "/home/groups/cfarhat/bin/aerof2"
AEROF_MODULES = "ml devel math; ml gcc/9.1.0 openmpi/4.0.3 imkl/2019"
PRANDTL = {"air": 0.72, "argon": 0.67}
CORES_PER_NODE = 24
NODES_PER_24 = 100000


def farfield_factor(kn):
    return max(1.64, min(27.1 * kn, 25.0), 8.0 * kn)


def size_max_factor(kn, ff):
    return max(0.05, kn / 20.0, ff / 160.0)


def nparts_for(n_nodes, max_nodes=10):
    return CORES_PER_NODE * int(np.clip(np.ceil(n_nodes / NODES_PER_24), 1, max_nodes))


def read_row(sparta_case, manifest=None):
    """The case's manifest row (numbers as floats): case.json `row`, else the manifest line."""
    p = os.path.join(sparta_case, "case.json")
    if os.path.exists(p):
        row = json.load(open(p))["row"]
    else:
        if manifest is None:
            raise FileNotFoundError("%s has no case.json; pass the campaign manifest" % sparta_case)
        name = os.path.basename(os.path.abspath(sparta_case))
        row = next((r for r in csv.DictReader(open(manifest)) if r["case"] == name), None)
        if row is None:
            raise KeyError("case %s not in %s" % (name, manifest))
    out = {}
    for k, v in row.items():
        try:
            out[k] = float(v)
        except (TypeError, ValueError):
            out[k] = v
    return out


def flow_for(row, gas_name, fit_w_low=0.5):
    g = GAS.get(gas_name)
    rho, T, M, Tw = float(row["rho_inf"]), float(row["T_inf_K"]), float(row["mach"]), float(row["T_wall_K"])
    T0 = T * (1 + 0.5 * (g.gamma - 1) * M * M)
    fit = GAS.sutherland_fit(g.mu, 0.9 * min(T, Tw), 1.05 * max(T0, Tw), T_split=Tw, w_low=fit_w_low)
    flow = {"gas": g.name, "mach": M, "alpha": 0, "beta": 0,
            "density": rho, "pressure": rho * g.R * T, "temperature": T, "wall_temperature": Tw,
            "gamma": g.gamma, "gas_constant": g.R, "prandtl": PRANDTL[g.name],
            "sutherland_constant": fit["mu0"], "sutherland_reference_temperature": fit["S"]}
    return flow, {**fit, "T_range_K": [0.9 * min(T, Tw), 1.05 * max(T0, Tw)], "T_split_K": Tw,
                  "w_low": fit_w_low, "T0_K": T0}


def min_concave_radius(row, L, n_out):
    """From the my_shapes generator when the row names a shape (as prep_myshape_case), else None."""
    if not row.get("shape") or not row.get("shape_manifest"):
        return None
    from rarefied.geometry import my_shapes_bridge
    _, info = my_shapes_bridge.from_manifest(row["shape"], row["shape_manifest"], size=L, n_out=n_out)
    r = info["min_concave_radius_m"]
    return None if not np.isfinite(r) else float(r)


def _sbatch(path, job, nodes, time, body, log, partition="cfarhat"):
    with open(path, "w") as f:
        f.write("#!/bin/bash\n#SBATCH -J %s\n#SBATCH -p %s\n#SBATCH --nodes=%d\n#SBATCH --ntasks-per-node=%d\n"
                "#SBATCH --time=%s\n#SBATCH -o %s\n\n%s" % (job, partition, nodes, CORES_PER_NODE, time, log, body))
    os.chmod(path, 0o755)


POSTPRO = """#!/bin/bash
# AERO-F postprocessing (run_aerof.sbatch calls it after step 2; heavy I/O: run in a job):
#   1. merge the nodal fields -> simulations/<sim>/postpro/<field>.xpost (read by aerof.stations);
#   2. wall heat flux / skin friction (aerof.ppwall) -> postpro/PPHeatFlux.xpost, PPSkinFriction.xpost;
#   3. xp2exo -> simulations/<sim>/<sim>.exo for ParaView (all output steps; the last = the final state).
set -uo pipefail
ROOT=%(root)s
SIM=%(name)s
D=$ROOT/simulations/$SIM
FIELDS="${FIELDS:-%(fields)s}"
DECK=$D/FluidFileABL2; [ -f $DECK ] || DECK=$D/FluidFileABL
mkdir -p $D/postpro
cd $D
( ml purge >/dev/null 2>&1; ml devel math viz >/dev/null 2>&1; ml gcc/9.1.0 netcdf/4.4.1.1 >/dev/null 2>&1
  for f in $FIELDS; do
    ls results/$f.bin* >/dev/null 2>&1 || { echo "no results/$f.bin*"; continue; }   # cluster-split: <f>.bin1 ...
    %(sower)s -fluid -merge -con $ROOT/data/fluidmodel.con -mesh $ROOT/data/fluidmodel.msh \\
      -result results/$f.bin -output postpro/$f -name $f -width 18 -precision 10 -quiet > /dev/null 2>&1 \\
      || echo "merge $f failed"      # sower's default -precision 4 quantizes wall gradients (v08: q_w in 15 percent steps)
  done )
( cd %(repo)s && source env.sh >/dev/null 2>&1 && PYTHONPATH=src:${PYTHONPATH:-} python3 - <<PY
from rarefied.aerof import ppwall
top, pp, deck = "$ROOT/sources/$SIM.top", "$D/postpro", "$DECK"
ppwall.heat_flux(top, pp, deck)
ppwall.skin_friction(top, pp, deck)
PY
) > $D/postpro/pp.log 2>&1 || echo "PPHeatFlux/PPSkinFriction failed, see $D/postpro/pp.log"
( ml purge >/dev/null 2>&1; ml devel math viz >/dev/null 2>&1; ml gcc/9.1.0 netcdf/4.4.1.1 >/dev/null 2>&1
  XP=""; for f in $FIELDS PPHeatFlux PPSkinFriction; do [ -f postpro/$f.xpost ] && XP="$XP postpro/$f.xpost"; done
  %(xp2exo)s $ROOT/sources/$SIM.top $SIM.exo $XP > postpro/xp2exo.log 2>&1 || echo "xp2exo failed, see postpro/xp2exo.log" )
echo "$SIM: $(ls postpro/*.xpost 2>/dev/null | wc -l) xpost fields, exo $(du -h $SIM.exo 2>/dev/null | cut -f1) -> $D/$SIM.exo"
"""
FIELDS = "Density Pressure Mach Temperature Velocity SkinFriction PressureCoefficient HFpUS"
XP2EXO = "/home/groups/cfarhat/bin/xp2exo"
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))


def write_postpro(root, name):
    """(Re)write <root>/postpro.sh: merge -> xpost, ppwall, xp2exo -> simulations/<name>/<name>.exo."""
    path = os.path.join(root, "postpro.sh")
    with open(path, "w") as f:
        f.write(POSTPRO % {"root": root, "name": name, "fields": FIELDS, "sower": _partition.SOWER,
                           "xp2exo": XP2EXO, "repo": REPO})
    os.chmod(path, 0o755)
    return path


def build(sparta_case, root, manifest=None, nparts=None, time="04:00:00", make_vtu=False, nthreads=1):
    """Mesh, partition, sower, recipe decks and job scripts for one SPARTA case. Returns case.json dict."""
    sparta_case = os.path.abspath(sparta_case)
    row = read_row(sparta_case, manifest)
    cg = json.load(open(os.path.join(sparta_case, "case_gas.json")))
    gas_name = cg.get("gas", "air")
    name = str(row["case"])
    root = os.path.abspath(root)
    meshdir = os.path.join(root, name)
    sim = os.path.join(root, "simulations", name)
    for d in ("sources", "data", "logs", os.path.join("simulations", name, "results"),
              os.path.join("simulations", name, "references"), os.path.join("simulations", name, "postpro")):
        os.makedirs(os.path.join(root, d), exist_ok=True)

    X = stage2.read_surf(os.path.join(sparta_case, cg["surf"]))
    L = float(row["L_m"])
    kn = float(row["mfp_inf_m"]) / L
    Re = float(row.get("Re_L", row.get("Re_D")))
    dn = blmesh.first_cell_for(L, Re)
    ff = farfield_factor(kn)
    smax = size_max_factor(kn, ff)
    R = _campaign.RULES
    p = geo.MeshParams(farfield_topology="extrude", farfield_factor=ff, thickness_factor=0.05,
                       reference_diameter=L, dn=dn, growth=R["aerof_bl_growth"],
                       bl_thickness_factor=R["aerof_bl_thickness_L"], size_max_factor=smax,
                       growth_rate=0.1, refine_dist_factor=0.25, n_station=0)
    rcon = min_concave_radius(row, L, len(X))
    n0 = nparts or CORES_PER_NODE
    rec = pipeline.run_case(name, X, meshdir, len(X), params=p, nparts=n0, make_vtu=make_vtu,
                            resample_curve=False, min_seg_frac=1e-6, min_concave_radius=rcon,
                            struct_top=True, struct_n_wall=0, struct_ref_length=L, nthreads=nthreads,
                            provenance={"sparta_case": sparta_case})
    if not rec["ok"]:
        raise RuntimeError("%s failed at %s: %s" % (name, rec["failed_stage"], rec["problems"]))
    Xm = np.loadtxt(os.path.join(meshdir, name + ".curve"))[:, :2]
    err = np.abs(Xm - X).max() if Xm.shape == X.shape else np.inf
    if err > 1e-9 * max(1.0, L):
        raise RuntimeError("%s: mesh wall differs from the SPARTA wall (max %.3g m)" % (name, err))

    # partitions from the node count (re-partition if the first guess differs)
    n_nodes = int(rec["quality"]["counts"]["nodes"])
    npart = nparts or nparts_for(n_nodes)
    top = "%s.top" % name
    if npart != n0:
        _partition.run_mpmetis(os.path.join(meshdir, top), npart, log_path=os.path.join(meshdir, name + ".mpmetis.log"),
                               n_elements=int(rec["quality"]["counts"]["tets"]))
    dec = "%s.top.dec.%d" % (name, npart)
    shutil.copy(os.path.join(meshdir, top), os.path.join(root, "sources", top))
    shutil.copy(os.path.join(meshdir, dec), os.path.join(root, "sources", dec))
    cmd = [_partition.SOWER, "-fluid", "-mesh", "sources/" + top, "-dec", "sources/" + dec]
    for c in sorted({1, 2, npart}):
        cmd += ["-cpu", str(c)]
    cmd += ["-output", "data/fluidmodel", "-cluster", "1"]
    with open(os.path.join(root, "data", "sower_mesh.log"), "w") as log:
        log.write(" ".join(cmd) + "\n\n"); log.flush()
        subprocess.run(cmd, cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True)

    flow, fit = flow_for(row, gas_name)
    le = rec["leading_edge"]
    decks = fluidfile_abl.write_case_decks(sim, name, flow, L, le["xyz"], le["flow_dir"],
                                           abl_triangleset="%s/%s_struct_nd.top" % (name, name))

    nodes = npart // CORES_PER_NODE
    body = """set -u
cd %(root)s
ml purge >/dev/null 2>&1; %(mods)s
t0=$(date +%%s); mpirun -np %(np)d %(aerof)s simulations/%(name)s/FluidFileABL > simulations/%(name)s/log_step1.out 2>&1
echo "step 1 exit=$? $(( $(date +%%s) - t0 )) s"
t0=$(date +%%s); mpirun -np %(np)d %(aerof)s simulations/%(name)s/FluidFileABL2 > simulations/%(name)s/log_step2.out 2>&1
echo "step 2 exit=$? $(( $(date +%%s) - t0 )) s; $(grep -E '^It ' simulations/%(name)s/log_step2.out | tail -1 | cut -c1-70)"
bash %(root)s/postpro.sh
""" % {"root": root, "mods": AEROF_MODULES, "np": npart, "aerof": AEROF, "name": name}
    _sbatch(os.path.join(root, "run_aerof.sbatch"), name[:40] + "-aerof", nodes, time, body,
            os.path.join(root, "logs", "aerof.%j.out"))
    write_postpro(root, name)

    case = {"name": name, "root": root, "sparta_case": sparta_case, "gas": gas_name, "row": row,
            "flow": flow, "sutherland_fit": fit, "ref_length": L, "kn_vhs": kn, "nparts": npart,
            "dn_m": dn, "farfield_factor": ff, "size_max_factor": smax, "min_concave_radius_m": rcon,
            "cfl2_max": 100, "builder": "rarefied.aerof.case_builder",
            "mesh": {"params": rec["mesh_params"], "bl": rec["bl"], "quality": rec["quality"].get("counts"),
                     "leading_edge": le}, "wall_match_max_m": float(err), "aerof_decks": decks}
    with open(os.path.join(root, "case.json"), "w") as f:
        json.dump(case, f, indent=1, default=str)
    return case
