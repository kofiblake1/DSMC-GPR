#!/usr/bin/env python3
"""Write the ParaView conversion and render launchers for a stage of argon
cylinder-style cases (rarefied.sparta.viz), and optionally run them.

Views: the near-body zoom [-D, 1.5D] x [-D, D] and a 50 mm stagnation window.

    python3 scripts/viz_stage.py --stage 2 --run $SCRATCH/argon_cylinder_m10/kn0p01 ...
"""

import argparse
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from rarefied.flow import argon  # noqa: E402
from rarefied.sparta import stage2, viz  # noqa: E402


def write(d, stage):
    c = json.load(open(os.path.join(d, "case.json")))["row"]
    g = json.load(open(os.path.join(d, "case_gas.json")))
    o = os.path.join(d, "out") if stage == 1 else os.path.join(d, "out", "stage%d" % stage)
    viz.write_convert(o, "grid_desc.stage%d.txt" % stage, g["nx"], g["ny"], name="grid_stage%d" % stage)
    P = stage2.read_surf(os.path.join(d, g["surf"]))
    D = c["L_m"]
    R = 0.5 * D
    fs = dict(n_inf=c["n_inf"], T_inf=c["T_inf_K"], U_inf=c["U_inf"], R=argon.R, gamma=argon.GAMMA,
              lam_inf=c["mfp_inf_m"])
    t = "Ar cylinder M10 Kn %g, stage %d" % (c["kn"], stage)
    pvd = "grid_stage%d.pvd" % stage
    names = ["stage%d" % stage, "stage%d_stag" % stage]
    viz.write_render(o, pvd, P, fs, [-D, 1.5 * D, -D, D], t, name=names[0], ranks=4)
    viz.write_render(o, pvd, P, fs, [-R - 0.03, -R + 0.02, -0.025, 0.025], t + " stagnation", name=names[1], ranks=4)
    return o, names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cases", nargs="+")
    ap.add_argument("--stage", type=int, default=2)
    ap.add_argument("--run", action="store_true", help="convert and render now (inside an allocation)")
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    for d in a.cases:
        o, names = write(d, a.stage)
        if not a.run:
            print("wrote launchers in", o)
            continue
        env = dict(os.environ, G2P_WORKERS=str(a.workers))
        rc = [subprocess.call("./run_grid2paraview_plus_chunked.sbatch > convert.log 2>&1", shell=True, cwd=o, env=env)]
        for n in names:
            rc.append(subprocess.call("timeout 900 ./run_render_%s.sh > render_%s.log 2>&1" % (n, n), shell=True, cwd=o))
        n_png = sum(len([f for f in os.listdir(os.path.join(o, "png_" + n)) if f.endswith(".png")])
                    for n in names if os.path.isdir(os.path.join(o, "png_" + n)))
        print("%s: convert exit %d, render exits %s, %d PNGs in %s" % (os.path.basename(d), rc[0], rc[1:], n_png, o))


if __name__ == "__main__":
    main()
