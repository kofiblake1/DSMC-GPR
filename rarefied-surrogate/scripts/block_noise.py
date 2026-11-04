#!/usr/bin/env python3
"""Per-station sampling-noise variances of the training targets from batch-means blocks (readiness L28).

    python3 scripts/block_noise.py <sparta_case> <aerof_case> --set stage3_00_thin [--tag ""]

Needs a stage-3 set sampled in B > 1 blocks (stage3_decks --n-blocks B) and <aerof_case>/cfd_stations<tag>.json
for it (scripts/case_targets.py). The targets are rebuilt from each block alone (rarefied.moments.targets.build
with block=k); for every numeric target leaf x (Hermite coefficients, log density ratio, theta_r, moments, ...)
    var(x) = s^2 over the B block values / B
is the variance of the full-window value (the blocks are consecutive, each much longer than a station's
correlation time). Also the derived Cp, Cf and total Ch of Hermite B (--key) with the CFD density.
Writes <aerof_case>/targets_noise<tag>.json:
    {"n_blocks": B, "station_set": ..., "stations": [{"station": k, "var": {leaf path: value or nested list}}]}
Leaf paths are the targets.json keys joined by "." (e.g. "B.v1_K4.coef_in_abs", "rot.theta_r",
"log_density_ratio"). For training WITH noise these are the fixed per-point noise variances; training
without noise simply ignores this file (the targets themselves are unchanged).
"""

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from rarefied.moments import targets as TG  # noqa: E402

K_B = 1.380649e-23
SKIP = ("ehist_in", "ehist_out", "station", "emax_K", "m_ref", "T_wall")


def leaves(d, p=""):
    """{path: float or ndarray} of the numeric leaves of one targets row."""
    out = {}
    for k, v in d.items():
        if k in SKIP or isinstance(v, (str, bool)) or v is None:
            continue
        if isinstance(v, dict):
            out.update(leaves(v, p + k + "."))
        else:
            out[p + k] = np.asarray(v, float)
    return out


def derived(r, row, key):
    """Cp, Cf, total Ch of Hermite B (CFD density) for one targets row."""
    rho, U, n_inf, T_inf, Tw = (float(row[k]) for k in ("rho_inf", "U_inf", "n_inf", "T_inf_K", "T_wall_K"))
    q, e_inf, p_inf = 0.5 * rho * U ** 2, 0.5 * rho * U ** 3, n_inf * K_B * T_inf
    mo = r["B"][key]["moments"]
    qrot = r["rot"]["q_rot"] if "rot" in r else 0.0
    return {"derived.Cp_B": (mo["pn"] - p_inf) / q, "derived.Cf_B": mo["pt"] / q,
            "derived.Ch_total_B": (mo["e_in"] - 2 * K_B * Tw * mo["Gin"] + qrot) / e_inf}


def compute(S, R, set_, tag="", key="v1_K4"):
    meta = json.load(open(os.path.join(S, "out", set_, "stations.json")))
    B = int(meta.get("n_blocks", 1))
    if B < 2:
        raise SystemExit("%s/%s has no batch-means blocks (n_blocks %d)" % (S, set_, B))
    row = json.load(open(os.path.join(S, "case.json")))["row"]
    cfd = os.path.join(R, "cfd_stations%s.json" % tag)
    per = []                                         # per block: {station: {path: value}}
    for b in range(B):
        # a single block is B x noisier in the tails: the edge gate applies to the full window only
        rows = TG.build(S, cfd, station_set=set_, edge_max=np.inf, block=b)
        per.append({r["station"]: {**leaves(r), **derived(r, row, key)} for r in rows})
    out = []
    for k in sorted(per[0]):
        var = {}
        # a near-empty station (wake) can lack a leaf in some block (an empty half has no coefficients) or
        # give log(0): such a target has no usable noise estimate there -> NaN (var = s^2 / B otherwise)
        paths = set().union(*(per[b][k] for b in range(B)))
        for path in sorted(paths):
            vals = [per[b][k].get(path) for b in range(B)]
            shape = next(np.shape(v) for v in vals if v is not None)
            X = np.array([np.full(shape, np.nan) if v is None or np.shape(v) != shape else v for v in vals], float)
            v = X.var(axis=0, ddof=1) / B if np.all(np.isfinite(X)) else np.full(shape, np.nan)
            var[path] = v.tolist() if v.ndim else float(v)
        out.append({"station": k, "var": var})
    return {"n_blocks": B, "station_set": set_, "key": key, "stations": out}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("sparta_case")
    ap.add_argument("aerof_case")
    ap.add_argument("--set", default="stage3_00_thin")
    ap.add_argument("--tag", default="", help="cfd_stations / output file suffix")
    ap.add_argument("--key", default="v1_K4")
    a = ap.parse_args()
    S, R = os.path.abspath(a.sparta_case), os.path.abspath(a.aerof_case)
    res = compute(S, R, a.set, a.tag, a.key)
    path = os.path.join(R, "targets_noise%s.json" % a.tag)
    json.dump(res, open(path, "w"))
    print("%s: %d stations, %d blocks -> %s" % (os.path.basename(S), len(res["stations"]), res["n_blocks"], path))


if __name__ == "__main__":
    main()
