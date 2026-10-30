#!/usr/bin/env python3
"""How far off is the UNCORRECTED CFD base, before any Hermite coefficients?

Per station, the wall moments of the zeroth-order base (no Hermite corrections),
against the DSMC station histogram and the DSMC surface:

(A0) single CFD Maxwellian n_cfd, u = (u_slip, 0, 0), T_gas (moments.targets reference):
     p_nn = n k T;  incoming-half shear p_tn = -m n u_slip s / sqrt(2 pi), s = sqrt(kT/m);
     energy flux = 0 (equilibrium, no normal drift) -- all wall heat flux must come
     from the Hermite corrections.
(B0) half Maxwellian: incoming half = the CFD Maxwellian on v_n < 0; outgoing half =
     diffuse re-emission at T_wall with Gamma_out = Gamma_in:
     Gamma_in = n s / sqrt(2 pi); p_nn = n k T / 2 + n_out k T_w / 2 with
     n_out = Gamma_in sqrt(2 pi) / s_w; shear as (A0); energy flux into the wall
     = Gamma_in (2 k T + m u_slip^2 / 2) - 2 k T_w Gamma_in.
Also the NS wall values, the DSMC station histogram's own moments, and the moments
of the two Hermite expansions about the CFD base (moments.targets, key `a_key`):
(A) full range -- Cp and Ch exact vs the histogram for K >= 3 / 4, Cf (a half-range
moment) not; (B) half range -- all four exact vs the histogram for K >= 4.
Errors: % of each coefficient's peak |DSMC|.

    python3 scripts/base_only_check.py kn0p01 kn0p1 kn1 kn5 kn10 --out base_only.png
"""

import argparse
import json
import os

import numpy as np

SCR = os.environ.get("SCRATCH", "")
K_B = 1.380649e-23


a_key = "v1_K4"     # coefficients about the CFD base (variance x1), K = 4 terms per axis


def load(kn, sparta_root, aerof_root):
    S, R = os.path.join(sparta_root, kn), os.path.join(aerof_root, kn)
    row = json.load(open(os.path.join(S, "case.json")))["row"]
    cfd = {c["station"]: c for c in json.load(open(os.path.join(R, "cfd_stations.json")))["stations"]}
    tg = json.load(open(os.path.join(R, "targets.json")))["stations"]
    dsmc = json.load(open(os.path.join(sparta_root, "hermite_convergence", "type1_own", "summary.json")))[kn]
    rho, U, n_inf = row["rho_inf"], row["U_inf"], row["n_inf"]
    q, e, p_inf = 0.5 * rho * U ** 2, 0.5 * rho * U ** 3, n_inf * K_B * row["T_inf_K"]
    T_w = row["T_wall_K"]
    out = {k: [] for k in ("ang", "wind", "Cp_A0", "Cf_A0", "Ch_A0", "Cp_B0", "Cf_B0", "Ch_B0", "Cp_hist", "Cf_hist",
                           "Ch_hist", "Cp_ns", "Cf_ns", "Ch_ns", "Cp_dsmc", "Cf_dsmc", "Ch_dsmc",
                           "Cp_HA", "Cf_HA", "Ch_HA", "Cp_HB", "Cf_HB", "Ch_HB")}
    for t in tg:
        k = t["station"]
        c = cfd[k]
        ang = -float(np.degrees(c["geo_theta_c"]))           # about the centroid, 0 upstream (any shape)
        M = t.get("m_ref", 6.63e-26)                # targets' reference mass (pre-10-29 files: argon)
        n, u, T = t["n_cfd"], t["ref"]["u_slip"], t["ref"]["T_cfd"]
        s, s_w = np.sqrt(K_B * T / M), np.sqrt(K_B * T_w / M)
        G = n * s / np.sqrt(2 * np.pi)
        pt = -M * n * u * s / np.sqrt(2 * np.pi)
        n_out = G * np.sqrt(2 * np.pi) / s_w
        out["ang"].append(ang)
        out["wind"].append(bool(c["geo_alpha"] >= -1e-9 and not c.get("corner", False)))
        out["Cp_A0"].append((n * K_B * T - p_inf) / q); out["Cf_A0"].append(pt / q); out["Ch_A0"].append(0.0)
        out["Cp_B0"].append((0.5 * n * K_B * T + 0.5 * n_out * K_B * T_w - p_inf) / q)
        out["Cf_B0"].append(pt / q)
        out["Ch_B0"].append(G * (2 * K_B * T + 0.5 * M * u * u - 2 * K_B * T_w) / e)
        for tag, mod in (("HA", "A"), ("HB", "B")):          # Hermite moments about the CFD base
            mo = t[mod][a_key]["moments"]
            out["Cp_" + tag].append((mo["pn"] - p_inf) / q); out["Cf_" + tag].append(mo["pt"] / q)
            out["Ch_" + tag].append(mo["e"] / e)
        hm = t["hist_moments"]
        out["Cp_hist"].append((hm["pn"] - p_inf) / q); out["Cf_hist"].append(hm["pt"] / q)
        out["Ch_hist"].append(hm["e"] / e)
        out["Cp_ns"].append((c["p_w"] - p_inf) / q); out["Cf_ns"].append(-c["tau_w"] / q); out["Ch_ns"].append(c["q_w"] / e)
        i = int(np.argmin(np.abs(np.array(dsmc["angle_deg"]) - ang)))
        for qq in ("Cp", "Cf", "Ch"):
            out[qq + "_dsmc"].append(dsmc[qq]["dsmc"][i])
    return row, {k: np.array(v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kns", nargs="+")
    ap.add_argument("--sparta-root", default=os.path.join(SCR, "argon_cylinder_m10"))
    ap.add_argument("--aerof-root", default=os.path.join(SCR, "argon_cylinder_m10_aerof"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    print("windward (wall faces the flow, corners excluded) max |model - DSMC surface| / peak |DSMC|, %:")
    print("  %-7s %-34s %-34s %-34s" % ("Kn", "Cp: NS / A0 / B0 / HermA / HermB", "Cf: NS / A0 / B0 / HermA / HermB",
                                         "Ch: NS / A0 / B0 / HermA / HermB"))
    data = {}
    for kn in a.kns:
        row, d = load(kn, a.sparta_root, a.aerof_root)
        data[kn] = (row, d)
        w = d["wind"]
        cells = []
        for qq in ("Cp", "Cf", "Ch"):
            pk = np.abs(d[qq + "_dsmc"]).max()
            err = lambda m: 100 * np.abs(d[qq + "_" + m] - d[qq + "_dsmc"])[w].max() / pk
            cells.append("%5.1f /%5.1f /%5.1f /%5.1f /%5.1f" % (err("ns"), err("A0"), err("B0"), err("HA"), err("HB")))
        print("  %-7s %-34s %-34s %-34s" % (kn, *cells))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, INK2, GRID, BG = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
    C = {"ns": "#2a78d6", "A0": "#eb6834", "B0": "#1baf7a"}
    plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.edgecolor": GRID})
    fig, ax = plt.subplots(len(a.kns), 3, figsize=(13, 2.8 * len(a.kns)), facecolor=BG, constrained_layout=True,
                           squeeze=False)
    for i, kn in enumerate(a.kns):
        row, d = data[kn]
        o = np.argsort(d["ang"]); x = d["ang"][o]
        for j, qq in enumerate(("Cp", "Cf", "Ch")):
            a_ = ax[i, j]
            a_.set_facecolor(BG); a_.grid(True, color=GRID, lw=0.8); a_.set_axisbelow(True)
            for sp in ("top", "right"):
                a_.spines[sp].set_visible(False)
            a_.plot(x, d[qq + "_dsmc"][o], "-", color=INK, lw=2.4, label="DSMC surface")
            a_.plot(x, d[qq + "_hist"][o], "o", color=INK2, ms=5, mfc="none", mew=1.0, label="DSMC station histogram")
            a_.plot(x, d[qq + "_HA"][o], "x", color="#e87ba4", ms=5, mew=1.3, label="Hermite (A) about CFD base, K=4")
            a_.plot(x, d[qq + "_HB"][o], "+", color="#8a5cc7", ms=6, mew=1.3, label="Hermite (B) about CFD base, K=4")
            a_.plot(x, d[qq + "_ns"][o], "-", color=C["ns"], lw=1.6, label="NS wall (AERO-F)")
            a_.plot(x, d[qq + "_A0"][o], "--", color=C["A0"], lw=1.6, marker="s", ms=3, label="A0: CFD Maxwellian only")
            a_.plot(x, d[qq + "_B0"][o], "--", color=C["B0"], lw=1.6, marker="^", ms=3, label="B0: CFD half + diffuse wall")
            a_.set_xticks([-180, -90, 0, 90, 180])
            if i == 0:
                a_.set_title({"Cp": "$C_p$", "Cf": "$C_f$", "Ch": "$C_h$"}[qq], fontsize=10)
            if j == 0:
                a_.set_ylabel("Kn %g" % row["kn"])
            if i == len(a.kns) - 1:
                a_.set_xlabel("$\\Phi$ from stagnation [deg]")
    ax[0, 0].legend(frameon=False, fontsize=7)
    fig.suptitle("Uncorrected CFD base moments vs DSMC (argon cylinder M10)", color=INK)
    fig.savefig(a.out, dpi=120, facecolor=BG)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
