#!/usr/bin/env python3
"""Quick feature screen on the passing campaign cases (numpy only).

    python3 scripts/feature_screen.py [--root $SCRATCH/air_campaign_v2] [--max-density-ratio 10]

1. PCA of the nondimensional inputs (features.station_table.INPUTS, rank-transformed to normal scores so heavy
   tails and units do not dominate): variance explained and the leading loadings -- which inputs are redundant.
2. Supervised screen: |Spearman rank correlation| between each input and each target -- which single inputs
   track each target most strongly (monotone association only; no interactions).
Targets: Hermite B incoming half, K = 4, density-absolute (a000, a100, a200, a300, a020), the odd-tangential
ones with the flow-aligned sign (x sign(u_slip)), plus log density ratio and theta_r.
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from rarefied.features import station_table as ST  # noqa: E402

COEF = {"a000": (0, 0, 0), "a100": (1, 0, 0), "a200": (2, 0, 0), "a300": (3, 0, 0), "a020": (0, 2, 0)}
ODD = {"a100", "a300"}


def ranks(x):
    """Average ranks (ties averaged), NaN kept as NaN."""
    out = np.full(len(x), np.nan)
    m = np.isfinite(x)
    v = x[m]
    o = np.argsort(v, kind="mergesort")
    r = np.empty(len(v))
    r[o] = np.arange(len(v))
    # average ties
    _, inv, cnt = np.unique(v, return_inverse=True, return_counts=True)
    s = np.bincount(inv, r)
    out[m] = (s / cnt)[inv]
    return out


def normal_scores(x):
    from math import erf  # noqa: F401  (only numpy needed below)
    r = ranks(x)
    n = np.isfinite(r).sum()
    p = (r + 0.5) / n
    # inverse normal CDF (Acklam's rational approximation is overkill; a probit via erfinv-free bisection)
    return np.sqrt(2) * _erfinv(2 * p - 1)


def _erfinv(y):
    a = 0.147
    ln = np.log(1 - y ** 2)
    t = 2 / (np.pi * a) + ln / 2
    return np.sign(y) * np.sqrt(np.sqrt(t ** 2 - ln / a) - t)


def spearman(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 10:
        return np.nan
    rx, ry = ranks(x[m]), ranks(y[m])
    return float(np.corrcoef(rx, ry)[0, 1])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=os.path.expandvars("$SCRATCH/air_campaign_v2"))
    ap.add_argument("--max-density-ratio", type=float, default=10.0)
    a = ap.parse_args()
    R = a.root
    ledger = json.load(open(R + "/ledger.json"))
    X, Y = [], {k: [] for k in list(COEF) + ["log_density_ratio", "theta_r"]}
    ncase = 0
    for case, e in sorted(ledger.items()):
        if e["status"] != "pass":
            continue
        row = dict(json.load(open(f"{R}/sparta/{case}/case.json"))["row"])
        row = {k: (float(v) if isinstance(v, str) and v.replace(".", "", 1).replace("e-", "").replace("e+", "")
                   .replace("-", "").isdigit() else v) for k, v in row.items()}
        row.setdefault("Re_D", row.get("Re_L"))
        L = float(json.load(open(f"{R}/aerof/{case}/case.json"))["ref_length"])
        cfd = json.load(open(f"{R}/aerof/{case}/cfd_stations.json"))
        tg = json.load(open(f"{R}/aerof/{case}/targets.json"))
        tgs = {t["station"]: t for t in tg["stations"]}
        ncase += 1
        for r in ST.case_rows(case, row, cfd, tg, L):
            c = tgs[r["station"]]["B"]["v1_K4"]["coef_in_abs"]
            if c is None or not (r["density_ratio"] < a.max_density_ratio):
                continue
            X.append([r[k] for k in ST.INPUTS])
            sgn = 1.0 if r["u_slip_U"] >= 0 else -1.0
            for k, (i, j, l) in COEF.items():
                Y[k].append((sgn if k in ODD else 1.0) * c[i][j][l])
            Y["log_density_ratio"].append(r["log_density_ratio"])
            Y["theta_r"].append(r["theta_r"])
    X = np.array(X, float)
    Y = {k: np.array(v, float) for k, v in Y.items()}
    print("%d passing cases, %d stations (density ratio < %g), %d inputs\n" % (ncase, len(X), a.max_density_ratio, X.shape[1]))

    # 1. PCA of the inputs (normal scores)
    Z = np.column_stack([normal_scores(X[:, j]) for j in range(X.shape[1])])
    ok = np.all(np.isfinite(Z), axis=1)
    Z = Z[ok] - Z[ok].mean(0)
    U_, s, Vt = np.linalg.svd(Z / Z.std(0), full_matrices=False)
    ev = s ** 2 / (s ** 2).sum()
    print("PCA of inputs (%d complete rows): variance explained by PC1..PC8: %s" % (
        len(Z), " ".join("%.0f%%" % (100 * v) for v in ev[:8])))
    print("  components needed for 90%% / 95%%: %d / %d" % (np.searchsorted(np.cumsum(ev), 0.90) + 1,
                                                          np.searchsorted(np.cumsum(ev), 0.95) + 1))
    for p in range(4):
        top = np.argsort(-np.abs(Vt[p]))[:5]
        print("  PC%d (%.0f%%): %s" % (p + 1, 100 * ev[p], ", ".join("%s %+.2f" % (ST.INPUTS[t], Vt[p, t]) for t in top)))

    # 2. supervised screen
    print("\nTop inputs by |Spearman rho| with each target:")
    for k, y in Y.items():
        rho = np.array([spearman(X[:, j], y) for j in range(X.shape[1])])
        top = np.argsort(-np.nan_to_num(np.abs(rho)))[:6]
        print("  %-18s %s" % (k, ", ".join("%s %+.2f" % (ST.INPUTS[t], rho[t]) for t in top)))


if __name__ == "__main__":
    main()
