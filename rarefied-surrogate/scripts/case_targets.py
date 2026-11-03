#!/usr/bin/env python3
"""One (SPARTA case, AERO-F case) pair, any gas / shape: CFD station extraction, Hermite targets,
checks and a figure. The generic successor of build_targets.py + plot_cfd_vs_dsmc.py (argon only).

    python3 scripts/case_targets.py <sparta_case> <aerof_case> [--set stage3_00_thin_dt] [--key v1_K4]

Writes <aerof_case>/cfd_stations.json, cfd_wall_nodes.npz, targets.json, and targets.png:
  Cp, Cf, Ch along the wall (Phi about the centroid, 0 upstream) -- DSMC surface (SPARTA compute surf,
  the truth), the station histograms, the NS wall values, and the Hermite (A) / (B) moments with the
  CFD density (the M11 contract); the density ratio rho_dsmc / rho_cfd; the CFD base-Maxwellian
  temperature against T_wall; the Hermite - DSMC errors along the wall.
Prints the coefficient errors (% of the DSMC surface peak; windward non-corner stations and all).
Energy: DSMC surface `ke` (translational); histogram and Hermite (B) energy with the diffuse-wall
closure e_in - 2 k T_w Gamma_in (the full two-half flux is biased on hot walls, readiness L20);
Hermite (A), a full-range fit, uses its full-range energy flux.
"""

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
import histo_surface_check as HSC  # noqa: E402
from rarefied.aerof import stations as CS  # noqa: E402
from rarefied.moments import targets as TG  # noqa: E402
from rarefied.sparta import stage2, stations as S_  # noqa: E402

K_B = 1.380649e-23


def surface_truth(D, meta, P):
    """DSMC surface Gamma_in, p_n, p_t, e per station (SPARTA compute surf over the sampling window)."""
    out = os.path.join(D, "out", meta["_set"])
    s0, s1 = meta["sample_steps"]
    S, _ = HSC.surf_window(out, s0, s1)
    col = {k: i for i, k in enumerate(HSC.SURF)}
    res = {}
    for sm in meta["stations"]:
        seg = S_.station_segments(sm, len(P))
        hit = seg[S[seg, col["n"]] > 0]
        if not len(hit):
            res[sm["station"]] = {q: np.nan for q in ("Gin", "pn", "pt", "e", "etot")}
            continue
        nh, th = np.array(sm["normal"]), np.array(sm["tangent"])
        tr = np.array([(S[hit, col["px"]] + S[hit, col["shx"]]).mean(), (S[hit, col["py"]] + S[hit, col["shy"]]).mean()])
        res[sm["station"]] = {"Gin": float(S[hit, col["nflux_incident"]].mean()), "pn": -float(tr @ nh),
                              "pt": -float(tr @ th), "e": float(S[hit, col["ke"]].mean()),
                              "etot": float(S[hit, col["etot"]].mean())}
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("sparta_case")
    ap.add_argument("aerof_case")
    ap.add_argument("--set", default="stage3_00_thin_dt")
    ap.add_argument("--key", default="v1_K4", help="targets key for the figure (variance scale, K)")
    ap.add_argument("--ch", choices=["trans", "total"], default="trans",
                    help="DSMC Ch truth: trans = SPARTA ke (translational); total = etot (translational + "
                         "rotational, what NS with gamma 1.4 conducts)")
    ap.add_argument("--plot-only", action="store_true", help="reuse cfd_stations.json / targets.json")
    ap.add_argument("--tag", default="", help="suffix for cfd_stations / targets / figure files (alternative sets)")
    a = ap.parse_args()
    S, R = os.path.abspath(a.sparta_case), os.path.abspath(a.aerof_case)
    case = json.load(open(os.path.join(R, "case.json")))
    sim, L = case["name"], float(case["ref_length"])
    row = json.load(open(os.path.join(S, "case.json")))["row"]
    if a.plot_only:
        res = json.load(open(os.path.join(R, "cfd_stations%s.json" % a.tag)))
        rows = json.load(open(os.path.join(R, "targets%s.json" % a.tag)))["stations"]
    else:
        res, _ = CS.extract(R, sim, S, station_set=a.set, out_tag=a.tag)
        rows = TG.build(S, os.path.join(R, "cfd_stations%s.json" % a.tag), station_set=a.set)
        with open(os.path.join(R, "targets%s.json" % a.tag), "w") as f:
            json.dump({"case": sim, "station_set": a.set, "stations": rows}, f)

    meta = json.load(open(os.path.join(S, "out", a.set, "stations.json"))); meta["_set"] = a.set
    cg = json.load(open(os.path.join(S, "case_gas.json")))
    P = stage2.read_surf(os.path.join(S, cg["surf"]))
    truth = surface_truth(S, meta, P)
    cst = {c["station"]: c for c in res["stations"]}
    rho, U, n_inf, T_inf, Tw = (float(row[k]) for k in ("rho_inf", "U_inf", "n_inf", "T_inf_K", "T_wall_K"))
    q, e_inf, p_inf = 0.5 * rho * U ** 2, 0.5 * rho * U ** 3, n_inf * K_B * T_inf

    def coeffs(mo, closure, qrot=0.0):
        e = (mo["e_in"] - 2 * K_B * Tw * mo["Gin"]) if closure and "e_in" in mo else mo["e"]
        return np.array([(mo["pn"] - p_inf) / q, mo["pt"] / q, (e + qrot) / e_inf])

    has_rot = all("rot" in r for r in rows)
    qrot = lambda r: r["rot"]["q_rot"] if (has_rot and a.ch == "total") else 0.0

    st = sorted(rows, key=lambda r: -np.degrees(cst[r["station"]]["geo_theta_c"]))
    ang = np.array([-np.degrees(cst[r["station"]]["geo_theta_c"]) for r in st])
    wind = np.array([cst[r["station"]]["geo_alpha"] >= -1e-9 and not cst[r["station"]].get("corner") for r in st])
    ekey = "etot" if a.ch == "total" else "e"
    T = np.array([[(truth[r["station"]]["pn"] - p_inf) / q, truth[r["station"]]["pt"] / q,
                   truth[r["station"]][ekey] / e_inf] for r in st])
    Ttr = np.array([truth[r["station"]]["e"] / e_inf for r in st])
    Hh = np.array([coeffs(r["hist_moments"], True, qrot(r)) for r in st])
    NS = np.array([[(cst[r["station"]]["p_w"] - p_inf) / q, -cst[r["station"]]["tau_w"] / q,
                    cst[r["station"]]["q_w"] / e_inf] for r in st])
    keys = sorted(st[0]["A"])
    pk = np.nanmax(np.abs(T), axis=0)
    print("%s (%s, Kn %.3g, M %.3g, Tw %.0f K), set %s: %d stations (%d windward non-corner)" % (
        sim, case["gas"], case["kn_vhs"], row["mach"], Tw, a.set, len(st), wind.sum()))
    dr = np.array([r["density_ratio"] for r in st])
    print("  density ratio rho_dsmc/rho_cfd: windward %.3f-%.3f, all %.3g-%.3g" % (
        dr[wind].min(), dr[wind].max(), dr.min(), dr.max()))
    err = lambda X: (100 * np.nanmax(np.abs(X - T)[wind], axis=0) / pk, 100 * np.nanmax(np.abs(X - T), axis=0) / pk)
    if has_rot:
        qr = np.array([r["rot"]["q_rot"] for r in st]) / e_inf
        sr = np.array([truth[r["station"]]["etot"] - truth[r["station"]]["e"] for r in st]) / e_inf
        print("  rotational wall flux: station q_rot vs DSMC surface (etot - ke): max |diff| %.1f %% of the rot peak,"
              " windward-integrated ratio %.3f; T_rot,in / T_cfd windward %.3f-%.3f" % (
                  100 * np.nanmax(np.abs(qr - sr)) / np.nanmax(np.abs(sr)), qr[wind].sum() / sr[wind].sum(),
                  min(r["rot"]["T_rot_in_over_T_cfd"] for r, w in zip(st, wind) if w),
                  max(r["rot"]["T_rot_in_over_T_cfd"] for r, w in zip(st, wind) if w)))
    elif a.ch == "total":
        print("  (no rotational sampling in this set: histogram / Hermite Ch are translational only)")
    print("  error vs DSMC surface, %% of peak (windward max | all max):      Cp            Cf            Ch")
    for name, X in [("histogram (closure energy)", Hh), ("NS wall (no slip)", NS)]:
        w, al = err(X)
        print("  %-34s" % name + "".join("  %5.1f | %5.1f" % (w[i], al[i]) for i in range(3)))
    figs = {}
    for mod in ("A", "B"):
        for key in keys:
            X = np.array([coeffs(r[mod][key]["moments"], mod == "B", qrot(r)) for r in st])
            Xs = np.array([coeffs(r[mod][key]["moments_shape_only"], mod == "B", qrot(r)) for r in st])
            w, al = err(X); ws, _ = err(Xs)
            figs[(mod, key)] = X
            print("  (%s) %-8s rho_cfd x coef_abs        " % (mod, key) + "".join("  %5.1f | %5.1f" % (w[i], al[i])
                                                                             for i in range(3))
                  + "    [shape only, no density term: Cp %.0f%%]" % ws[0])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, INK2, GRID, BG = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
    C = {"dsmc": INK, "hist": "#eb6834", "ns": "#7a5bbf", "A": "#2a78d6", "B": "#1a9e77"}
    fig, ax = plt.subplots(2, 3, figsize=(16, 8.5), facecolor=BG, constrained_layout=True)
    titles = ["$C_p$", "$C_f$", "$C_h$ = total wall energy flux (DSMC etot = trans + rot)" if a.ch == "total"
              else "$C_h$ = translational wall energy flux (DSMC ke)"]
    for j in range(3):
        a_ = ax[0, j]
        a_.set_facecolor(BG); a_.grid(True, color=GRID, lw=0.6)
        a_.plot(ang, T[:, j], "-", color=C["dsmc"], lw=2.2, label="DSMC surface" + (" (etot)" if j == 2 and
                                                                                   a.ch == "total" else ""))
        if j == 2 and a.ch == "total":
            a_.plot(ang, Ttr, "-", color=INK2, lw=1.0, label="DSMC surface ke (translational part)")
            a_.legend(frameon=False, fontsize=8, loc="lower right")
        a_.plot(ang, Hh[:, j], "o", color=C["hist"], ms=5, label="station histogram")
        a_.plot(ang, NS[:, j], "--", color=C["ns"], lw=1.4, label="NS wall (no slip)")
        a_.plot(ang, figs[("A", a.key)][:, j], "s", mfc="none", color=C["A"], ms=6, label="Hermite A %s, rho_cfd" % a.key)
        a_.plot(ang, figs[("B", a.key)][:, j], "^", mfc="none", color=C["B"], ms=6, label="Hermite B %s, rho_cfd" % a.key)
        a_.set_title(titles[j], loc="left"); a_.set_xticks([-180, -90, 0, 90, 180])
    ax[0, 0].legend(frameon=False, fontsize=8)
    a_ = ax[1, 0]; a_.set_facecolor(BG); a_.grid(True, color=GRID, lw=0.6)
    a_.semilogy(ang, dr, "o-", color=INK, ms=4); a_.axhline(1, color=INK2, lw=0.8)
    a_.set_title("density ratio $\\rho_{dsmc}/\\rho_{cfd}$ (log)", loc="left")
    a_ = ax[1, 1]; a_.set_facecolor(BG); a_.grid(True, color=GRID, lw=0.6)
    a_.plot(ang, [r["ref"]["T_cfd"] for r in st], "-", color=C["ns"], label="CFD base T (slip-jump)")
    if has_rot:
        a_.plot(ang, [r["rot"]["T_rot_in"] for r in st], "o-", color=C["B"], ms=3, lw=1,
                label="DSMC T_rot, incoming (flux-weighted)")
        a_.plot(ang, [r["rot"]["T_rot_out"] for r in st], ":", color=C["B"], lw=1.2,
                label="DSMC T_rot, outgoing")
    Tw_arr = np.full(len(st), Tw)
    a_.plot(ang, Tw_arr, ":", color=INK2, label="T_wall")
    a_.set_title("base-Maxwellian / rotational temperature [K]", loc="left"); a_.legend(frameon=False, fontsize=8)
    a_ = ax[1, 2]; a_.set_facecolor(BG); a_.grid(True, color=GRID, lw=0.6)
    for mod in ("A", "B"):
        X = figs[(mod, a.key)]
        a_.plot(ang, 100 * (X[:, 0] - T[:, 0]) / pk[0], "-", color=C[mod], lw=1.2, label="%s Cp" % mod)
        a_.plot(ang, 100 * (X[:, 2] - T[:, 2]) / pk[2], ":", color=C[mod], lw=1.4, label="%s Ch" % mod)
    a_.axhline(0, color=INK2, lw=0.8); a_.set_title("Hermite - DSMC surface [% of peak]", loc="left")
    a_.legend(frameon=False, fontsize=8, ncol=2)
    for a_ in ax[1]:
        a_.set_xlabel("$\\Phi$ about centroid, 0 = upstream [deg]"); a_.set_xticks([-180, -90, 0, 90, 180])
    fig.suptitle("%s: %s, Kn %.3g, Mach %.3g, T_w %.0f K, L %.3g m -- targets with the CFD density (set %s)" % (
        sim, case["gas"], case["kn_vhs"], row["mach"], Tw, L, a.set), color=INK)
    out = os.path.join(R, ("targets%s.png" if a.ch == "trans" else "targets_ch_total%s.png") % a.tag)
    fig.savefig(out, dpi=130, facecolor=BG)
    print("  wrote", out)


if __name__ == "__main__":
    main()
