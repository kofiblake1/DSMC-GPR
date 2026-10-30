#!/usr/bin/env python3
"""Full tangential skin friction Cf = 2|t_tan| / (rho U^2) -> postpro/PPSkinFriction.xpost

AERO-F output that its own postprocessing lacks; see src/rarefied/aerof/ppwall.py.
Run after the xpost files exist (the case's postpro.sh calls this):

    python3 scripts/pp_skin_friction.py --root <case_root> [--case NAME] [--deck FluidFileABL2]

<case_root> is the folder holding sources/, data/ and simulations/.
"""

import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from rarefied.aerof import ppwall  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=".", help="case root (sources/, simulations/)")
    ap.add_argument("--case", help="simulation name (default: the only one)")
    ap.add_argument("--deck", default="FluidFileABL2",
                    help="deck to read gas/freestream constants from")
    ap.add_argument("--top", help="fluid .top (default sources/<case>.top)")
    a = ap.parse_args()
    root = os.path.abspath(a.root)
    case = a.case or os.path.basename(glob.glob(os.path.join(root, "simulations", "*"))[0])
    sim = os.path.join(root, "simulations", case)
    top = a.top or os.path.join(root, "sources", case + ".top")
    out = ppwall.skin_friction(top, os.path.join(sim, "postpro"), os.path.join(sim, a.deck))
    print("wrote", out)


if __name__ == "__main__":
    main()
