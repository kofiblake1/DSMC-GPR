#!/usr/bin/env python3
"""Test J (docs/handoffs/aerof_base_drain_next_experiments.md §3.1): mass budget of the
cylinder base region of an AERO-F solution, per unit span, on the z = 0 plane.

Contour Gamma = boundary of the base region minus the wall: the arc r = 2D for |phi| <= 45 deg
plus the rays phi = +-45 deg from r = D/2 to 2D (phi from the downstream +x axis); n points out
of the region. For each requested output step:

  Mdot_adv     = int_Gamma rho u.n ds                (net advective outflow)
  Mdot_num_est = int_Gamma (a h/2) d(rho)/dn ds      (linearised first-order HLLE density
                                                      dissipation inflow; a = sqrt(gamma R T),
                                                      h = mean edge length at the node)
  M_CV         = int_base rho dA                     (triangles with centroid in the region)

normalised by rho_inf U_inf D, and rho_inf D^2. Quadrature with N and 2N points along Gamma
(the change is reported). The other z plane is compared over the base region.

    python3 scripts/aerof_base_mass_budget.py <case_root> <sim> --postpro <dir> --steps -1 [-5 ...]
            [--n 2000] [--out budget.json]
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from rarefied.aerof import base_diag as B  # noqa: E402
from rarefied.aerof import stations as CS  # noqa: E402


def contour(D, n):
    """Midpoints, unit outward normals and lengths of n quadrature panels on Gamma."""
    R0, R1, ph = B.BASE_R[0] * D, B.BASE_R[1] * D, np.radians(B.BASE_PHI_DEG)
    L_arc, L_ray = 2 * ph * R1, R1 - R0
    n_arc = max(8, int(round(n * L_arc / (L_arc + 2 * L_ray))))
    n_ray = max(4, (n - n_arc) // 2)
    t = (np.arange(n_arc) + 0.5) / n_arc * 2 * ph - ph
    P = [np.column_stack((R1 * np.cos(t), R1 * np.sin(t)))]
    N = [np.column_stack((np.cos(t), np.sin(t)))]
    S = [np.full(n_arc, L_arc / n_arc)]
    r = R0 + (np.arange(n_ray) + 0.5) / n_ray * L_ray
    for s in (+1, -1):                               # ray at phi = s*45 deg, outward = s * e_phi
        a = s * ph
        P.append(np.column_stack((r * np.cos(a), r * np.sin(a))))
        N.append(np.tile([-s * np.sin(a), s * np.cos(a)], (n_ray, 1)))
        S.append(np.full(n_ray, L_ray / n_ray))
    return np.vstack(P), np.vstack(N), np.concatenate(S)


def budget(pf, D, n, gamma, Rgas):
    P, Nrm, ds = contour(D, n)
    v = pf.interp(P, ("rho", "ux", "uy", "T", "drdx", "drdy", "h"))
    ok = np.isfinite(v["rho"])
    un = v["ux"] * Nrm[:, 0] + v["uy"] * Nrm[:, 1]
    dn = v["drdx"] * Nrm[:, 0] + v["drdy"] * Nrm[:, 1]
    a = np.sqrt(gamma * Rgas * v["T"])
    flux = v["rho"] * un
    inflow_frac = float(ds[ok][flux[ok] < 0].sum() / ds[ok].sum())
    return {"Mdot_adv": float(np.sum((flux * ds)[ok])),
            "Mdot_num_est": float(np.sum((0.5 * a * v["h"] * dn * ds)[ok])),
            "inflow_length_frac": inflow_frac, "points_missed": int((~ok).sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("sim")
    ap.add_argument("--postpro", required=True)
    ap.add_argument("--steps", type=int, nargs="+", default=[-1])
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--D", type=float, default=0.3048)
    ap.add_argument("--no-plane-check", action="store_true")
    ap.add_argument("--r-max", type=float, default=B.BASE_R[1],
                    help="outer radius of the base region in D (default 2; use < farfield radius, e.g. 1.5 at Kn 0.01)")
    ap.add_argument("--out")
    a = ap.parse_args()
    B.BASE_R = (B.BASE_R[0], a.r_max)
    case, flow = B.case_info(a.root)
    rinf, Uinf = flow["density"], flow["mach"] * np.sqrt(flow["gamma"] * flow["gas_constant"] * flow["temperature"])
    ids, xy, tris, _ = B.plane(a.root, a.sim)
    h = B.node_edge_length(xy, tris)
    cen = xy[tris].mean(1)
    in_cv = B.base_mask(cen, a.D)
    area = B.tri_areas(xy, tris)
    base_nodes = B.base_mask(xy, a.D)
    rows = []
    for st in a.steps:
        s = B.state(a.postpro, ids, st)
        pf = CS.PlaneField(xy, tris, {"rho": s["rho"], "ux": s["ux"], "uy": s["uy"], "T": s["T"], "h": h})
        g = pf.node_grad("rho"); pf.f["drdx"], pf.f["drdy"] = g[:, 0], g[:, 1]
        b1 = budget(pf, a.D, a.n, flow["gamma"], flow["gas_constant"])
        b2 = budget(pf, a.D, 2 * a.n, flow["gamma"], flow["gas_constant"])
        M_cv = float(np.sum(area[in_cv] * s["rho"][tris[in_cv]].mean(1)))
        row = {"step": st,
               "Mdot_adv_norm": b2["Mdot_adv"] / (rinf * Uinf * a.D),
               "Mdot_num_est_norm": b2["Mdot_num_est"] / (rinf * Uinf * a.D),
               "ratio_adv_over_num": b2["Mdot_adv"] / b2["Mdot_num_est"] if b2["Mdot_num_est"] != 0 else float("nan"),
               "M_CV_norm": M_cv / (rinf * a.D ** 2),
               "quadrature_rel_change_adv": abs(b2["Mdot_adv"] - b1["Mdot_adv"]) / max(abs(b2["Mdot_adv"]), 1e-300),
               "quadrature_rel_change_num": abs(b2["Mdot_num_est"] - b1["Mdot_num_est"]) / max(abs(b2["Mdot_num_est"]), 1e-300),
               "inflow_length_frac": b2["inflow_length_frac"], "points_missed": b2["points_missed"],
               "base_min_rho_over_rinf": float(s["rho"][base_nodes].min() / rinf)}
        if not a.no_plane_check:
            row["other_plane"] = B.other_plane_diff(a.root, a.sim, ids, a.postpro, st, base_nodes)
        rows.append(row)
        print(json.dumps(row), flush=True)
    if a.out:
        json.dump({"root": a.root, "sim": a.sim, "postpro": a.postpro, "n": a.n, "base_r_over_D": list(B.BASE_R), "rows": rows},
                  open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
