#!/usr/bin/env python3
"""Paper figure: pairplot of the campaign v2 design (Mach, altitude, wall temperature, Knudsen number).

    source env.sh
    python3 scripts/figures/fig_campaign_pairplot.py [--manifest <manifest.csv>] [--out docs/figures/campaign_pairplot]

Every case in the campaign is shown (the manifest less <manifest dir>/excluded_cases.txt), whatever its run status.
Layout as rarefied.plotting.pairplot (off-diagonal case scatter, diagonal histograms, no gridlines). Kn is on a log
axis (it was sampled log-uniform). Writes <out>.svg and <out>.png.
"""

import argparse
import csv
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")

from rarefied.plotting import save, use_style  # noqa: E402
from rarefied.plotting.pairplot import pairplot  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MANIFEST = os.path.join(REPO, "config/campaigns/air_m5-10_80-120km_kn0.05-5_tw500-2500/manifest.csv")

# (manifest column, axis label: name on the first line, symbol [unit] on the second, axis scale)
PARAMS = [("mach", "Mach number\n" r"$M_\infty$", "linear"),
          ("altitude_km", "Altitude\n" r"$h$ [km]", "linear"),
          ("T_wall_K", "Wall temperature\n" r"$T_w$ [K]", "linear"),
          ("kn", "Knudsen number\n" r"$\mathrm{Kn}$", "log")]


def load(manifest):
    ex_path = os.path.join(os.path.dirname(os.path.abspath(manifest)), "excluded_cases.txt")
    excluded = ({l.split()[0] for l in open(ex_path) if l.strip() and not l.startswith("#")}
                if os.path.exists(ex_path) else set())
    return [r for r in csv.DictReader(open(manifest)) if r["case"] not in excluded]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", default=MANIFEST)
    ap.add_argument("--out", default=os.path.join(REPO, "docs/figures/campaign_pairplot"))
    a = ap.parse_args()

    rows = load(a.manifest)
    X = {p: np.array([float(r[p]) for r in rows]) for p, _, _ in PARAMS}

    use_style()
    fig = pairplot(X, PARAMS)
    paths = save(fig, a.out)
    print("wrote %s (%d cases)" % (", ".join(paths), len(rows)))


if __name__ == "__main__":
    main()
