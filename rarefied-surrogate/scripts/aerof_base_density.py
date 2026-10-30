#!/usr/bin/env python3
"""Base-region (near-wake) density history of an AERO-F cylinder run, one line per
output step of a merged Density.xpost: min rho/rho_inf over the domain and in the
base region (r < 2 D, |phi| < 45 deg from the downstream +x axis), and node counts
below 1e-3 / 1e-5 rho_inf. DSMC at Kn 1 holds the base at min ~3e-3 n_inf.

    python3 scripts/aerof_base_density.py <Density.xpost> <case .top> --n-inf 4.247e18 [--D 0.3048]
"""

import argparse

import numpy as np

M_AR = 6.63e-26


def node_xy(top):
    X = []
    with open(top) as f:
        f.readline()
        for line in f:
            w = line.split()
            if w[0] == "Elements":
                break
            X.append(w[1:3])
    return np.array(X, float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("xpost")
    ap.add_argument("top")
    ap.add_argument("--n-inf", type=float, required=True)
    ap.add_argument("--D", type=float, default=0.3048)
    ap.add_argument("--every", type=int, default=1, help="print every k-th output step")
    a = ap.parse_args()
    X = node_xy(a.top)
    r = np.hypot(X[:, 0], X[:, 1]) / a.D
    base = (r < 2) & (np.abs(np.degrees(np.arctan2(X[:, 1], X[:, 0]))) < 45)
    rinf = a.n_inf * M_AR
    print("%4s %10s %10s %8s %8s" % ("out", "min", "min_base", "n<1e-3", "n<1e-5"))
    with open(a.xpost) as f:
        f.readline()
        n = int(f.readline())
        k = 0
        while f.readline():
            q = np.array([float(f.readline()) for _ in range(n)]) / rinf
            if k % a.every == 0:
                print("%4d %10.2e %10.2e %8d %8d" % (k, q.min(), q[base].min(), (q < 1e-3).sum(), (q < 1e-5).sum()),
                      flush=True)
            k += 1


if __name__ == "__main__":
    main()
