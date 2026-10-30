#!/usr/bin/env python3
"""Write in.stage2 for a case that has finished stage 1 (stage2.size + stage2.write_stage2).

Sizing from the case's latest stage-1 grid dump (out/grid.*.dump): lambda_ref = 10th percentile
in a 2-cell wall band, refinement levels and blocks, dt2, run length (rarefied.sparta.stage2).
The row comes from case.json `row` (the grid's actual inner cell from case_gas.json); the
molecular mass from the case's gas (rarefied.flow.gas).

    python3 scripts/stage2_decks.py <case_dir> [...]
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from rarefied.flow import gas as GAS  # noqa: E402
from rarefied.sparta import stage2  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cases", nargs="+")
    a = ap.parse_args()
    for D in a.cases:
        D = os.path.abspath(D)
        cg = json.load(open(os.path.join(D, "case_gas.json")))
        row = dict(json.load(open(os.path.join(D, "case.json")))["row"], cell_inner_m=cg["h_inner_m"])
        dumps = sorted(glob.glob(os.path.join(D, "out", "grid.*.dump")), key=lambda f: int(f.split(".")[-2]))
        if not dumps:
            raise SystemExit("%s: no stage-1 grid dump in out/" % D)
        sz = stage2.size(row, dumps[-1], os.path.join(D, cg["surf"]), float(cg["dt_s"]), cg["domain"],
                         mass=GAS.get(cg.get("gas", "air")).m_mean)
        path = stage2.write_stage2(D, row, sz)
        print("%s: %d level(s), finest cell %.3g m, dt2 %.3g s, %d steps, cells ~%d, particles ~%.3g (from %s)"
              % (path, sz["levels"], sz["h_finest_m"], sz["dt2_s"], sz["steps"], sz["cells_stage2_est"],
                 sz["particles_stage2_est"], os.path.basename(dumps[-1])))


if __name__ == "__main__":
    main()
