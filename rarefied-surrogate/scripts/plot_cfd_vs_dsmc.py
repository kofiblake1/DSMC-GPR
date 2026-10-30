#!/usr/bin/env python3
"""Per-station CFD (AERO-F, no-slip NS + a-posteriori slip/jump) vs DSMC for the
argon cylinder: Cp, Cf, Ch, and the base-Maxwellian temperature and density.

    python3 scripts/plot_cfd_vs_dsmc.py kn0p01 kn0p1 kn5 --out $SCRATCH/argon_cylinder_m10_aerof/cfd_vs_dsmc.png
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from rarefied.io import histo_stations as H  # noqa: E402
from rarefied.moments import mixture as MX  # noqa: E402

SCR = os.environ.get("SCRATCH", "")
K_B = 1.380649e-23


def load(kn, sparta_root, aerof_root, station_set):
    S, R = os.path.join(sparta_root, kn), os.path.join(aerof_root, kn)
    row = json.load(open(os.path.join(S, "case.json")))["row"]
    cfd = json.load(open(os.path.join(R, "cfd_stations.json")))["stations"]
    tg = {t["station"]: t for t in json.load(open(os.path.join(R, "targets.json")))["stations"]}
    meta = json.load(open(os.path.join(S, "out", station_set, "stations.json")))
    mix = MX.Stations(os.path.join(S, "out", station_set), meta, S)      # mass-weighted for a mixture
    c = H.centers(mix.hdr)
    T3, N3, Z3 = np.meshgrid(c, c, c, indexing="ij")
    rho, U, n_inf = row["rho_inf"], row["U_inf"], row["n_inf"]
    q, e, p_inf = 0.5 * rho * U ** 2, 0.5 * rho * U ** 3, n_inf * K_B * row["T_inf_K"]
    out = {k: [] for k in ("ang", "Cp_cfd", "Cp_dsmc", "Cf_cfd", "Cf_dsmc", "Ch_cfd", "Ch_dsmc",
                           "T_cfd", "T_noslip_area", "T_dsmc", "n_cfd", "n_dsmc")}
    for cr in cfd:
        k = cr["station"]
        t = tg[k]
        d = mix.station(k, 1.0)                      # pmf and m_mix only (area-independent)
        W, M = d["pmf"], d["m_mix"]                  # T = m_mix <c^2>_rho / 3k for a mass-weighted pmf
        mu = [(W * X).sum() for X in (T3, N3, Z3)]
        out["ang"].append(-float(np.degrees(cr["geo_theta_c"])))     # about the centroid, 0 upstream
        out["Cp_cfd"].append((cr["p_w"] - p_inf) / q); out["Cf_cfd"].append(-cr["tau_w"] / q)
        out["Ch_cfd"].append(cr["q_w"] / e)
        hm = t["hist_moments"]
        out["Cp_dsmc"].append((hm["pn"] - p_inf) / q); out["Cf_dsmc"].append(hm["pt"] / q)
        out["Ch_dsmc"].append(hm["e"] / e)
        out["T_cfd"].append(cr["T_gas"]); out["T_noslip_area"].append(cr["area_T"])
        out["T_dsmc"].append(M * sum((W * (X - u) ** 2).sum() for X, u in zip((T3, N3, Z3), mu)) / (3 * K_B))
        out["n_cfd"].append(t["n_cfd"] / n_inf); out["n_dsmc"].append(t["n_dsmc"] / n_inf)
    return row, {k: np.array(v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kns", nargs="+")
    ap.add_argument("--sparta-root", default=os.path.join(SCR, "argon_cylinder_m10"))
    ap.add_argument("--aerof-root", default=os.path.join(SCR, "argon_cylinder_m10_aerof"))
    ap.add_argument("--station-set", default="stage3_00_thin")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    CFD, DS, INK, INK2, GRID, BG = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
    plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.edgecolor": GRID})
    cols = [("Cp", "$C_p$"), ("Cf", "$C_f$"), ("Ch", "$C_h$"), ("T", "wall-gas T [K]"), ("n", "$n / n_\\infty$")]
    fig, ax = plt.subplots(len(a.kns), len(cols), figsize=(17, 2.9 * len(a.kns)), facecolor=BG,
                           constrained_layout=True, squeeze=False)
    for i, kn in enumerate(a.kns):
        row, d = load(kn, a.sparta_root, a.aerof_root, a.station_set)
        o = np.argsort(d["ang"])
        x = d["ang"][o]
        for j, (key, title) in enumerate(cols):
            a_ = ax[i, j]
            a_.set_facecolor(BG); a_.grid(True, color=GRID, lw=0.8); a_.set_axisbelow(True)
            for sp in ("top", "right"):
                a_.spines[sp].set_visible(False)
            if key == "T":
                a_.plot(x, d["T_cfd"][o], "-", color=CFD, lw=2, label="CFD $T_w + T_{jump}$")
                a_.plot(x, d["T_noslip_area"][o], "--", color=INK2, lw=1.2, label="CFD no-slip, station avg")
                a_.plot(x, d["T_dsmc"][o], "o", color=DS, ms=4, mec=BG, label="DSMC histogram")
            elif key == "n":
                a_.plot(x, d["n_cfd"][o], "-", color=CFD, lw=2, label="CFD $p_w/(k T_{gas})$")
                a_.plot(x, d["n_dsmc"][o], "o", color=DS, ms=4, mec=BG, label="DSMC station")
                a_.set_yscale("log")
            else:
                a_.plot(x, d[key + "_cfd"][o], "-", color=CFD, lw=2, label="CFD (NS wall)")
                a_.plot(x, d[key + "_dsmc"][o], "o", color=DS, ms=4, mec=BG, label="DSMC station histogram")
            a_.set_xticks([-180, -90, 0, 90, 180])
            if i == 0:
                a_.set_title(title, fontsize=10)
            if j == 0:
                a_.set_ylabel("Kn %g" % row["kn"])
            if i == len(a.kns) - 1:
                a_.set_xlabel("$\\Phi$ from stagnation [deg]")
            if i == 0 and j in (0, 3, 4):
                a_.legend(frameon=False, fontsize=7)
    fig.suptitle("Argon cylinder M10: AERO-F (no-slip NS, a-posteriori slip/jump) vs DSMC, per station", color=INK)
    fig.savefig(a.out, dpi=120, facecolor=BG)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
