#!/usr/bin/env python3
"""Test K (docs/handoffs/aerof_base_drain_next_experiments.md §3.1): NS-stress realizability and
continuum-breakdown maps of an AERO-F solution (z = 0 plane), plus the DSMC breakdown parameter.

Per node:
  tau = mu(T) [grad u + grad u^T - (2/3) div u I]  (3x3, d/dz = 0, w = 0; Sutherland from case.json;
                                                    zero bulk viscosity)
  Rz  = lambda_max(tau) / p,  p = rho R T          (moment set realizable  <=>  Rz <= 1)
  Kn_GLL = max(lambda |grad rho|/rho, lambda |grad T|/T, lambda |grad |u|| / max(|u|, a)),
           lambda = VHS mfp (rarefied.flow.argon.mfp, the SPARTA-consistent definition), a = sound speed;
           the velocity term is normalised by max(|u|, a) so it stays finite where u -> 0 (no-slip wall)
Also the old |tau|/p measure (max principal shear + |mean normal stress|) for the cross-check
against the log's base medians (0.2 / 4 / 340 at Kn 0.01 / 0.1 / 1).

Outputs (to --out-dir): <tag>_realizability.npz (node maps), <tag>_realizability.png,
<tag>_summary.json (base-region fractions Rz > 1, Kn_GLL > 0.05, medians), and with --sparta-case
<tag>_station_flags.json: per DSMC station (stage3_00_thin) the max and mean of Rz and Kn_GLL over
sample points in the station and the flags Rz>1, KnGLL>0.05.  The flags are NOT applied anywhere.
With --dsmc-dumps, the DSMC Kn_GLL map from the averaged SPARTA grid dumps.

    python3 scripts/aerof_realizability.py <case_root> <sim> --postpro <dir> [--step -1] --tag kn1_C
            [--sparta-case $SCRATCH/argon_cylinder_m10/kn1] [--dsmc-dumps 20] --out-dir <dir>
"""

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from rarefied.aerof import base_diag as B  # noqa: E402
from rarefied.aerof import stations as CS  # noqa: E402
from rarefied.flow import argon  # noqa: E402

KN_GLL_CUT, RZ_CUT = 0.05, 1.0


def stress_ratio(pf, mu, p):
    gu, gv = pf.node_grad("ux"), pf.node_grad("uy")
    div = gu[:, 0] + gv[:, 1]
    txx = mu * (2 * gu[:, 0] - 2 / 3 * div)
    tyy = mu * (2 * gv[:, 1] - 2 / 3 * div)
    tzz = mu * (-2 / 3 * div)
    txy = mu * (gu[:, 1] + gv[:, 0])
    c, d = 0.5 * (txx + tyy), np.sqrt((0.5 * (txx - tyy)) ** 2 + txy ** 2)
    lam_max = np.maximum(c + d, tzz)
    old = d + np.abs(c)
    return lam_max / p, old / p


def kn_gll(pf, lam, a_sound):
    """pf holds rho, T and U = |u|; NaN gradients (nodes only on degenerate triangles) are ignored."""
    out = np.zeros(len(pf.xy))
    for nm in ("rho", "T", "U"):
        g = np.linalg.norm(pf.node_grad(nm), axis=1)
        q = np.maximum(np.abs(pf.f[nm]), a_sound) if nm == "U" else np.maximum(np.abs(pf.f[nm]), 1e-300)
        out = np.fmax(out, lam * g / q)
    return out


def dsmc_kn_gll(sparta_case, n_dumps, D):
    """Kn_GLL from the last n_dumps averaged SPARTA stage-3 grid dumps (cell centres,
    Delaunay triangulation with triangles inside the body or overly long edges removed)."""
    from matplotlib.tri import Triangulation
    fs = sorted(glob.glob(os.path.join(sparta_case, "out", "stage3_00", "grid.*.dump")))[-n_dumps:]
    A = np.mean([np.loadtxt(f, skiprows=9) for f in fs], axis=0)
    x, y, n, T, u, v = A[:, 1], A[:, 2], A[:, 3], A[:, 4], A[:, 6], A[:, 7]
    keep = (n > 0) & (T > 0)
    x, y, n, T, u, v = (q[keep] for q in (x, y, n, T, u, v))
    # lambda from the AVERAGED n and T (VHS, as for NS): averaging SPARTA's per-dump lambda column is
    # dominated by dumps in which a sparse cell held no particles (lambda ~ 1e18-1e30 m)
    lam = np.vectorize(argon.mfp)(n * argon.M, T)
    tri = Triangulation(x, y)
    t = tri.triangles
    c = np.column_stack((x[t].mean(1), y[t].mean(1)))
    elen = np.max([np.hypot(x[t[:, i]] - x[t[:, (i + 1) % 3]], y[t[:, i]] - y[t[:, (i + 1) % 3]]) for i in range(3)], axis=0)
    ok = (np.hypot(c[:, 0], c[:, 1]) > 0.5 * D) & (elen < 0.2 * D)
    xy = np.column_stack((x, y))
    pf = CS.PlaneField(xy, t[ok], {"rho": n, "T": T, "U": np.hypot(u, v)})
    used = np.zeros(len(x), bool); used[t[ok].ravel()] = True
    k = kn_gll(pf, lam, np.sqrt(argon.GAMMA * argon.R * T))
    return xy[used], k[used]


def station_flags(sparta_case, pf, D, n_mc=3000, seed=0):
    from matplotlib.path import Path
    from rarefied.sparta import stage2, stations as S_
    out_dir = os.path.join(sparta_case, "out", "stage3_00_thin")
    meta = json.load(open(os.path.join(out_dir, "stations.json")))
    geo = {g["index"]: g for g in S_.read_station_file(os.path.join(out_dir, "stations.txt"))}
    cg = json.load(open(os.path.join(sparta_case, "case_gas.json")))
    P = stage2.read_surf(os.path.join(sparta_case, cg["surf"]))
    body = Path(P)
    rng = np.random.default_rng(seed)
    rows = []
    for sm in meta["stations"]:
        k = sm["station"]
        pts = []
        for part in geo[k]["parts"]:
            poly = S_.polygon(part, n_arc=720)
            if len(poly) < 3:
                continue
            tri = [(poly[0], poly[j], poly[j + 1]) for j in range(1, len(poly) - 1)]
            ta = np.array([S_._shoelace(np.array(tt)) for tt in tri])
            m = max(32, int(n_mc * ta.sum() / max(S_.gas_area(geo[k], P), 1e-300)))
            pick = rng.choice(len(tri), m, p=ta / ta.sum())
            uu, vv = rng.random(m), rng.random(m)
            f = uu + vv > 1; uu[f], vv[f] = 1 - uu[f], 1 - vv[f]
            a0, a1, a2 = (np.array([tt[i] for tt in tri])[pick] for i in range(3))
            pts.append(a0 + uu[:, None] * (a1 - a0) + vv[:, None] * (a2 - a0))
        pts = np.vstack(pts)
        pts = pts[~body.contains_points(pts)]
        iv = pf.interp(pts, ("Rz", "KnGLL"))
        ok = np.isfinite(iv["Rz"])
        nrm = np.asarray(sm["normal"], float)               # outward normal; on the cylinder = polar angle
        rows.append({"station": k, "angle_from_x_deg": float(np.degrees(np.arctan2(nrm[1], nrm[0]))),
                     "Rz_max": float(np.max(iv["Rz"][ok])), "Rz_mean": float(np.mean(iv["Rz"][ok])),
                     "KnGLL_max": float(np.max(iv["KnGLL"][ok])), "KnGLL_mean": float(np.mean(iv["KnGLL"][ok])),
                     "flag_Rz_gt_1": bool(np.max(iv["Rz"][ok]) > RZ_CUT),
                     "flag_KnGLL_gt_0p05": bool(np.max(iv["KnGLL"][ok]) > KN_GLL_CUT),
                     "points": int(ok.sum())})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("sim")
    ap.add_argument("--postpro", required=True)
    ap.add_argument("--step", type=int, default=-1)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--D", type=float, default=0.3048)
    ap.add_argument("--sparta-case")
    ap.add_argument("--dsmc-dumps", type=int, default=0)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    case, flow = B.case_info(a.root)
    ids, xy, tris, _ = B.plane(a.root, a.sim)
    s = B.state(a.postpro, ids, a.step)
    p = s["rho"] * flow["gas_constant"] * s["T"]
    mu = CS.sutherland(s["T"], flow["sutherland_constant"], flow["sutherland_reference_temperature"])
    pf = CS.PlaneField(xy, tris, {"ux": s["ux"], "uy": s["uy"], "rho": s["rho"], "T": s["T"],
                                  "U": np.hypot(s["ux"], s["uy"])})
    Rz, old = stress_ratio(pf, mu, p)
    lam = np.vectorize(argon.mfp)(s["rho"], s["T"])
    K = kn_gll(pf, lam, np.sqrt(flow["gamma"] * flow["gas_constant"] * s["T"]))
    pf.f["Rz"], pf.f["KnGLL"] = Rz, K
    base = B.base_mask(xy, a.D)
    summ = {"tag": a.tag, "root": a.root, "postpro": a.postpro, "step": a.step,
            "base_nodes": int(base.sum()),
            "base_frac_Rz_gt_1": float(np.mean(Rz[base] > RZ_CUT)),
            "base_frac_KnGLL_gt_0p05": float(np.mean(K[base] > KN_GLL_CUT)),
            "base_median_Rz": float(np.nanmedian(Rz[base])), "base_max_Rz": float(np.nanmax(Rz[base])),
            "base_median_old_tau_over_p": float(np.nanmedian(old[base])),
            "base_median_KnGLL": float(np.nanmedian(K[base])),
            "nan_nodes": int(np.isnan(Rz).sum()),
            "domain_frac_Rz_gt_1": float(np.mean(Rz > RZ_CUT)),
            "domain_frac_KnGLL_gt_0p05": float(np.mean(K > KN_GLL_CUT))}
    np.savez_compressed(os.path.join(a.out_dir, a.tag + "_realizability.npz"), xy=xy, tris=tris, Rz=Rz,
                        tau_over_p_old=old, KnGLL=K, rho=s["rho"], T=s["T"])
    if a.sparta_case:
        rows = station_flags(a.sparta_case, pf, a.D)
        json.dump({"tag": a.tag, "note": "flags computed, NOT applied", "stations": rows},
                  open(os.path.join(a.out_dir, a.tag + "_station_flags.json"), "w"), indent=1)
        summ["stations_flag_Rz"] = int(sum(r["flag_Rz_gt_1"] for r in rows))
        summ["stations_flag_KnGLL"] = int(sum(r["flag_KnGLL_gt_0p05"] for r in rows))
        summ["stations_total"] = len(rows)
    dsmc = None
    if a.sparta_case and a.dsmc_dumps > 0:
        dxy, dk = dsmc_kn_gll(a.sparta_case, a.dsmc_dumps, a.D)
        db = B.base_mask(dxy, a.D)
        summ["dsmc_base_frac_KnGLL_gt_0p05"] = float(np.mean(dk[db] > KN_GLL_CUT))
        summ["dsmc_base_median_KnGLL"] = float(np.nanmedian(dk[db]))
        dsmc = (dxy, dk)
        np.savez_compressed(os.path.join(a.out_dir, a.tag + "_dsmc_knGLL.npz"), xy=dxy, KnGLL=dk)
    json.dump(summ, open(os.path.join(a.out_dir, a.tag + "_summary.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))
    plot(a, xy, tris, Rz, K, dsmc)


def plot(a, xy, tris, Rz, K, dsmc):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.tri import Triangulation
    D = a.D
    n = 3 if dsmc else 2
    fig, ax = plt.subplots(1, n, figsize=(6 * n, 5), constrained_layout=True)
    tri = Triangulation(xy[:, 0], xy[:, 1], tris)
    th = np.linspace(0, 2 * np.pi, 400)
    for i, (v, lab) in enumerate(((Rz, "Rz = lambda_max(tau)/p  (>1: not realizable)"), (K, "Kn_GLL (NS)"))):
        w = np.clip(np.nan_to_num(np.abs(v), nan=1e-4, posinf=1e8), 1e-4, 1e8)
        pc = ax[i].tripcolor(tri, w, shading="gouraud", norm=LogNorm(1e-3, 1e4))
        ax[i].tricontour(tri, w, levels=[RZ_CUT if i == 0 else KN_GLL_CUT], colors="k", linewidths=0.8)
        fig.colorbar(pc, ax=ax[i], shrink=0.8)
        ax[i].set_title(lab, fontsize=9)
    if dsmc:
        dxy, dk = dsmc
        dt = Triangulation(dxy[:, 0], dxy[:, 1])
        dc = np.column_stack((dxy[dt.triangles, 0].mean(1), dxy[dt.triangles, 1].mean(1)))
        dt.set_mask(np.hypot(dc[:, 0], dc[:, 1]) < 0.5 * D)          # no interpolation across the body
        pc = ax[2].tripcolor(dt, np.clip(np.nan_to_num(dk, nan=1e-4, posinf=1e8), 1e-4, 1e8),
                             shading="gouraud", norm=LogNorm(1e-3, 1e4))
        fig.colorbar(pc, ax=ax[2], shrink=0.8)
        ax[2].set_title("Kn_GLL (DSMC)", fontsize=9)
    for x in ax:
        x.plot(0.5 * D * np.cos(th), 0.5 * D * np.sin(th), "k", lw=1)
        x.set_xlim(-2.5 * D, 4 * D); x.set_ylim(-3 * D, 3 * D); x.set_aspect("equal")
    fig.suptitle(a.tag)
    fig.savefig(os.path.join(a.out_dir, a.tag + "_realizability.png"), dpi=110)


if __name__ == "__main__":
    main()
