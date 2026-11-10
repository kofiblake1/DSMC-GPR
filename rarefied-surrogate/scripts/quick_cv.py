#!/usr/bin/env python3
"""Quick predictability test (numpy only): case-grouped 5-fold CV of two simple models on the passing cases.

    python3 scripts/quick_cv.py [--root $SCRATCH/air_campaign_v2]

Inputs: features.station_table.INPUTS, the signed tangential ones flow-aligned (u_slip -> |u_slip|; d/ds and
tangential gradients x sign(u_slip)), rank-transformed to normal scores. Targets as scripts/feature_screen.py
(Hermite B incoming K4 density-absolute; odd-tangential flow-aligned; theta_r, log density ratio). Stations with
density ratio >= 10 are left out. Models: linear ridge and k-nearest neighbours (k = 10, distance-weighted).
Reported: held-out R^2 = 1 - SSE / SS_tot over whole held-out cases (1 = perfect, 0 = no better than the mean).
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import feature_screen as FS  # noqa: E402

SIGNED = ("u_slip_U", "dutdn_L_U", "dpds_L_rhoU2", "dTds_L_Tinf")


def load(root, max_dr=10.0):
    import json
    from rarefied.features import station_table as ST
    ledger = json.load(open(root + "/ledger.json"))
    X, Y, G = [], {k: [] for k in list(FS.COEF) + ["log_density_ratio", "theta_r"]}, []
    for case, e in sorted(ledger.items()):
        if e["status"] != "pass":
            continue
        row = dict(json.load(open(f"{root}/sparta/{case}/case.json"))["row"])
        row.setdefault("Re_D", row.get("Re_L"))
        L = float(json.load(open(f"{root}/aerof/{case}/case.json"))["ref_length"])
        cfd = json.load(open(f"{root}/aerof/{case}/cfd_stations.json"))
        tg = json.load(open(f"{root}/aerof/{case}/targets.json"))
        tgs = {t["station"]: t for t in tg["stations"]}
        for r in ST.case_rows(case, row, cfd, tg, L):
            c = tgs[r["station"]]["B"]["v1_K4"]["coef_in_abs"]
            if c is None or not (r["density_ratio"] < max_dr):
                continue
            sgn = 1.0 if r["u_slip_U"] >= 0 else -1.0
            X.append([(sgn * r[k] if k in SIGNED else r[k]) for k in ST.INPUTS])
            for k, (i, j, l) in FS.COEF.items():
                Y[k].append((sgn if k in FS.ODD else 1.0) * c[i][j][l])
            Y["log_density_ratio"].append(r["log_density_ratio"])
            Y["theta_r"].append(r["theta_r"])
            G.append(case)
    return np.array(X, float), {k: np.array(v, float) for k, v in Y.items()}, np.array(G)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=os.path.expandvars("$SCRATCH/air_campaign_v2"))
    a = ap.parse_args()
    X, Y, G = load(a.root)
    Z = np.column_stack([FS.normal_scores(X[:, j]) for j in range(X.shape[1])])
    cases = np.unique(G)
    rng = np.random.default_rng(0)
    fold = dict(zip(rng.permutation(cases), np.arange(len(cases)) % 5))
    f = np.array([fold[g] for g in G])
    print("%d cases, %d stations, %d inputs; case-grouped 5-fold CV, held-out R^2" % (len(cases), len(Z), Z.shape[1]))
    print("  %-18s %8s %8s" % ("target", "ridge", "kNN"))
    for name, y in Y.items():
        m = np.all(np.isfinite(Z), 1) & np.isfinite(y)
        lo, hi = np.percentile(y[m], [1, 99])           # trim the 1 % tails so a few outliers do not set R^2
        m &= (y >= lo) & (y <= hi)
        pr, pk = np.full(len(y), np.nan), np.full(len(y), np.nan)
        for k in range(5):
            tr, te = m & (f != k), m & (f == k)
            A = np.column_stack([Z[tr], np.ones(tr.sum())])
            w = np.linalg.solve(A.T @ A + 1.0 * np.eye(A.shape[1]), A.T @ y[tr])
            pr[te] = np.column_stack([Z[te], np.ones(te.sum())]) @ w
            D = ((Z[te][:, None, :] - Z[tr][None, :, :]) ** 2).sum(-1)
            nn = np.argsort(D, 1)[:, :10]
            wt = 1 / (np.sqrt(np.take_along_axis(D, nn, 1)) + 1e-6)
            pk[te] = (y[tr][nn] * wt).sum(1) / wt.sum(1)
        r2 = lambda p: 1 - np.sum((y[m] - p[m]) ** 2) / np.sum((y[m] - y[m].mean()) ** 2)
        print("  %-18s %8.2f %8.2f" % (name, r2(pr), r2(pk)))


if __name__ == "__main__":
    main()
