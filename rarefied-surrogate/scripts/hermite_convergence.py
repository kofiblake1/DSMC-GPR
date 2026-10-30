#!/usr/bin/env python3
"""Hermite spectral fits of the stage-3 station distributions, and the
convergence of their cheap moments with the number of coefficients.

Uses the existing code unchanged: rarefied.moments.hermite.
fit_hermite_distribution_3d (type=1: centred and scaled by the distribution's
own mean and variance, grid projection, as in moments.pipeline) and the
analytic moment evaluations in rarefied.reconstruct.flux
(fast_momentum_flux_from_3D_hermite_fit: p_nn full range, p_tn over the
incoming half v_n < 0; fast_heat_flux_from_3D_hermite_fit: full-range energy
flux). The incident number flux uses the same Q_n_p / Q_n_p_half integrals.
k terms per axis -> k^3 coefficients: k = 1..6 -> 1, 8, 27, 64, 125, 216.

Each coefficient is compared with (a) the same moment of the sampled
distribution -- pure truncation error -- and (b) the DSMC surface (compute
surf). Density = sum(weight) / (samples * station gas area); for a mixture the mass-weighted
pmf with rho (rarefied.moments.mixture), so Gin is then (incoming mass flux) / m_mean. Energy is the
physical full-distribution flux (no wall closure). Errors are % of each
coefficient's peak |DSMC| value.

    python3 scripts/hermite_convergence.py $SCRATCH/argon_cylinder_m10/kn* --set stage3_00_thin \
        --out $SCRATCH/argon_cylinder_m10/hermite_convergence -j 24
"""

import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
import histo_surface_check as HSC  # noqa: E402
from rarefied.flow import gas as GAS  # noqa: E402
from rarefied.moments import mixture as MX  # noqa: E402
from rarefied.moments.hermite import fit_hermite_distribution_3d  # noqa: E402
from rarefied.reconstruct.flux import (Q_n_p, Q_n_p_half, fast_heat_flux_from_3D_hermite_fit,  # noqa: E402
                                       fast_momentum_flux_from_3D_hermite_fit)
from rarefied.sparta import stage2, stations as S_  # noqa: E402

KS = (1, 2, 3, 4, 5, 6)
QS = ("Gin", "Cp", "Cf", "Ch")


def hermite_gin(fit, n_i):
    """Incident number flux n int_{v_n<0} (-v_n) f, from the fit (same Q integrals as flux.py)."""
    t = fit["terms"]
    sT, sN, sZ = (np.sqrt(fit[v]) for v in ("var_T", "var_N", "var_Z"))
    out = 0.0
    K = t.shape[0]
    for k in range(K):
        qT = Q_n_p(k, 0, fit["mean_T"], sT)
        for l in range(K):
            qN = Q_n_p_half(l, 1, fit["mean_N"], sN)
            for m in range(K):
                out += t[k, l, m] * qT * qN * Q_n_p(m, 0, fit["mean_Z"], sZ)
    return -n_i / (sT * sN * sZ) * out


def work(task):
    """One station: distribution moments and Hermite moments for each k."""
    out, meta, D, k_st, area, m, norm, (ftype, mscale, vscale) = task
    mix = MX.Stations(out, meta, D)                           # mass-weighted for a mixture (M18)
    st = mix.station(k_st, area)
    n_i = st["rho"] / m
    data = HSC.dist_data(st["pmf"], mix.hdr)
    pmf = data["joint_pmf"]
    T, N, Z = data["Tdata"], data["Ndata"], data["Zdata"]
    p_inf, q_inf, e_inf, nU = norm
    d = HSC.station_moments(data, n_i, m, shear="incident", energy="full")
    dist = {"Gin": d["Gin"] / nU, "Cp": (d["pn"] - p_inf) / q_inf, "Cf": d["pt"] / q_inf, "Ch": d["e"] / e_inf}
    # pdf scale for the relative L2 error (normalized coordinates, as the fit reports it)
    dV = (T[1, 0, 0] - T[0, 0, 0]) * (N[0, 1, 0] - N[0, 0, 0]) * (Z[0, 0, 1] - Z[0, 0, 0])
    mT, mN, mZ = (float((pmf * X).sum()) for X in (T, N, Z))
    s3 = np.sqrt(float((pmf * (T - mT) ** 2).sum()) * float((pmf * (N - mN) ** 2).sum())
                 * float((pmf * (Z - mZ) ** 2).sum()))
    vT, vN, vZ = (float((pmf * (X - mu) ** 2).sum()) for X, mu in ((T, mT), (N, mN), (Z, mZ)))
    ref_mean, ref_var = (mscale * mT, mscale * mN, mscale * mZ), (vscale * vT, vscale * vN, vscale * vZ)
    s3 = np.sqrt(np.prod(ref_var)) if ftype == 2 else s3       # the fit reports errors in its own scaled coordinates
    pdf_rms = float(np.sqrt(np.mean((pmf / dV * s3) ** 2)))
    herm = []
    for k in KS:
        if ftype == 1:
            fit, err = fit_hermite_distribution_3d(data, type=1, use_quadrature=False, n_terms=k)
        else:
            fit, err = fit_hermite_distribution_3d(data, type=2, use_quadrature=False, mean=ref_mean,
                                                   var=ref_var, n_terms=k)
        pn = fast_momentum_flux_from_3D_hermite_fit(1, 1, fit, n_i, m_spec=m)
        pt = fast_momentum_flux_from_3D_hermite_fit(0, 1, fit, n_i, m_spec=m)
        e = -fast_heat_flux_from_3D_hermite_fit(fit, n_i, m_spec=m)
        herm.append({"k": k, "n_coef": k ** 3, "L2_rel": err["mean_L2"] / pdf_rms, "Linf": err["L_inf"],
                     "Gin": hermite_gin(fit, n_i) / nU, "Cp": (pn - p_inf) / q_inf, "Cf": pt / q_inf,
                     "Ch": e / e_inf, "terms": fit["terms"].tolist(),
                     "mean": [fit["mean_T"], fit["mean_N"], fit["mean_Z"]],
                     "var": [fit["var_T"], fit["var_N"], fit["var_Z"]]})
    return k_st, dist, herm


def case_tasks(D, set_, variant=(1, 1.0, 1.0)):
    out = os.path.join(D, "out", set_)
    meta = json.load(open(os.path.join(out, "stations.json")))
    cg = json.load(open(os.path.join(D, "case_gas.json")))
    row = json.load(open(os.path.join(D, "case.json")))["row"]
    m = GAS.get(cg.get("gas", "argon")).m_mean               # reference mass; fluxes use rho = n m
    s0, s1 = meta["sample_steps"]
    S, _ = HSC.surf_window(out, s0, s1)
    col = {k: i for i, k in enumerate(HSC.SURF)}
    P = stage2.read_surf(os.path.join(D, cg["surf"]))
    geo = {g["index"]: g for g in S_.read_station_file(os.path.join(D, meta["station_file"]))}
    rho, U, n_inf = row["rho_inf"], row["U_inf"], row["n_inf"]
    norm = (n_inf * HSC.K_B * row["T_inf_K"], 0.5 * rho * U ** 2, 0.5 * rho * U ** 3, n_inf * U)
    tasks, dsmc, info = [], {}, {}
    for sm in meta["stations"]:                               # matched by id, not position (L9)
        k = sm["station"]
        tasks.append((out, meta, D, k, S_.gas_area(geo[k], P), m, norm, variant))
        seg = S_.station_segments(sm, len(P))                 # wrap-aware (L8)
        info[k] = {"ang": S_.station_angle_deg(P, seg), "windward": S_.windward(sm),
                   "corner": bool(sm.get("corner", False))}
        hit = seg[S[seg, col["n"]] > 0]
        nh, th = np.array(sm["normal"]), np.array(sm["tangent"])
        tr = np.array([(S[hit, col["px"]] + S[hit, col["shx"]]).mean(), (S[hit, col["py"]] + S[hit, col["shy"]]).mean()])
        dsmc[k] = {"Gin": float(S[hit, col["nflux_incident"]].mean()) / norm[3],
                   "Cp": (-float(tr @ nh) - norm[0]) / norm[1], "Cf": -float(tr @ th) / norm[1],
                   "Ch": float(S[hit, col["ke"]].mean()) / norm[2]}
    return row, meta, tasks, dsmc, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cases", nargs="+")
    ap.add_argument("--set", default="stage3_00_thin")
    ap.add_argument("--out", required=True)
    ap.add_argument("--variant", default="1,1,1",
                    help="fit type, mean scale, variance scale: '1,1,1' = type 1 (own mean/var, as moments.pipeline "
                         "runs); '2,1.25,1.25' = the pipeline's intended scaled reference; '2,1,2' = variance x2")
    ap.add_argument("-j", "--jobs", type=int, default=int(os.environ.get("SLURM_CPUS_ON_NODE", 8)))
    a = ap.parse_args()
    v = a.variant.split(",")
    variant = (int(v[0]), float(v[1]), float(v[2]))
    os.makedirs(a.out, exist_ok=True)
    cases = {}
    for D in a.cases:
        row, meta, tasks, dsmc, info = case_tasks(os.path.abspath(D), a.set, variant)
        cases[row["case"]] = {"row": row, "meta": meta, "tasks": tasks, "dsmc": dsmc, "info": info}
    allt = [t for c in cases.values() for t in c["tasks"]]
    owner = [name for name, c in cases.items() for _ in c["tasks"]]
    with Pool(a.jobs) as pool:
        res = pool.map(work, allt, chunksize=1)
    for name, (k, dist, herm) in zip(owner, res):
        cases[name].setdefault("st", {})[k] = {"dist": dist, "herm": herm, "dsmc": cases[name]["dsmc"][k]}
    summary = {}
    for name, c in cases.items():
        ks = sorted(c["st"])
        # any shape (L11): Phi about the centroid; windward = wall faces the flow, corners excluded
        ang = np.array([c["info"][k]["ang"] for k in ks])
        wind = np.array([c["info"][k]["windward"] and not c["info"][k]["corner"] for k in ks])
        sm = {"kn": c["row"]["kn"], "n_coef": [k ** 3 for k in KS], "angle_deg": ang.tolist()}
        for q in QS:
            ds = np.array([c["st"][k]["dsmc"][q] for k in ks])
            di = np.array([c["st"][k]["dist"][q] for k in ks])
            pk = np.nanmax(np.abs(ds))
            hv = np.array([[c["st"][k]["herm"][i][q] for k in ks] for i in range(len(KS))])
            sm[q] = {"peak": pk, "dsmc": ds.tolist(), "dist": di.tolist(), "herm": hv.tolist(),
                     "dist_vs_dsmc_max": float(np.nanmax(np.abs(di - ds)[wind]) / pk * 100),
                     "herm_vs_dsmc_max": (np.nanmax(np.abs(hv - ds)[:, wind], axis=1) / pk * 100).tolist(),
                     "herm_vs_dist_max": (np.nanmax(np.abs(hv - di)[:, wind], axis=1) / pk * 100).tolist()}
        sm["L2_rel_median"] = [float(np.median([c["st"][k]["herm"][i]["L2_rel"] for k in ks])) for i in range(len(KS))]
        summary[name] = sm
        with open(os.path.join(a.out, "%s_fits.json" % name), "w") as f:
            json.dump({"case": name, "set": a.set, "stations": {str(k): c["st"][k] for k in ks}}, f)
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    for name, sm in summary.items():
        print("%s (Kn %g): windward max error, %% of peak; columns = 1 8 27 64 125 216 coefficients" % (name, sm["kn"]))
        for q in QS:
            print("  %-3s vs DSMC  %s   (distribution itself %.2f)" % (q, " ".join("%6.2f" % v for v in sm[q]["herm_vs_dsmc_max"]),
                                                                      sm[q]["dist_vs_dsmc_max"]))
            print("  %-3s vs dist  %s" % ("", " ".join("%6.2f" % v for v in sm[q]["herm_vs_dist_max"])))
        print("  pdf relative L2 (median)  %s" % " ".join("%6.3f" % v for v in sm["L2_rel_median"]))
    plot(summary, a.out)


def style(plt):
    INK, INK2, GRID, BG = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.edgecolor": GRID})
    return INK, INK2, GRID, BG


def axes_style(ax, GRID, BG):
    ax.set_facecolor(BG)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def plot(summary, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, INK2, GRID, BG = style(plt)
    CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]     # validated categorical slots 1-5
    MK = ["o", "s", "^", "D", "v"]
    ORD = ["#86b6ef", "#5598e7", "#2a78d6", "#256abf", "#184f95", "#0d366b"]   # ordinal blue, k = 1..6
    titles = {"Gin": "incident flux  $\\Gamma_{in} / (n_\\infty U_\\infty)$", "Cp": "$C_p$", "Cf": "$C_f$ (incoming half)",
              "Ch": "$C_h$ (full distribution)"}
    names = sorted(summary, key=lambda n: summary[n]["kn"])
    nc = summary[names[0]]["n_coef"]

    # 1) convergence summary: Hermite vs DSMC (top), vs the sampled distribution (bottom)
    fig, ax = plt.subplots(2, 4, figsize=(15, 7), sharex=True, facecolor=BG, constrained_layout=True)
    for j, q in enumerate(QS):
        for r, key in enumerate(("herm_vs_dsmc_max", "herm_vs_dist_max")):
            a_ = ax[r, j]
            axes_style(a_, GRID, BG)
            for i, n in enumerate(names):
                y = np.maximum(summary[n][q][key], 1e-4)
                a_.plot(nc, y, "-", marker=MK[i], color=CAT[i], lw=2, ms=6, mec=BG, mew=1.0,
                        label="Kn %g" % summary[n]["kn"])
                a_.annotate("Kn %g" % summary[n]["kn"], (nc[-1], y[-1]), xytext=(4, 0), textcoords="offset points",
                            fontsize=8, color=INK2, va="center")
                if r == 0:
                    a_.axhline(max(summary[n][q]["dist_vs_dsmc_max"], 1e-4), color=CAT[i], lw=0.8, ls=":")
            a_.set_xscale("log")
            a_.set_yscale("log")
            a_.set_xticks(nc)
            a_.set_xticklabels([str(v) for v in nc])
            a_.set_xlim(0.8, 400)
            if r == 0:
                a_.set_title(titles[q], fontsize=11)
            if r == 1:
                a_.set_xlabel("Hermite coefficients ($k^3$)")
        ax[0, 0].set_ylabel("vs DSMC surface\nwindward max error [% of peak]")
        ax[1, 0].set_ylabel("vs sampled distribution\n(truncation) [% of peak]")
    ax[0, 0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("Hermite expansion of the station distributions: moment convergence  [%s]  "
                 "(dotted: sampled distribution vs DSMC)" % os.path.basename(out.rstrip("/")), color=INK)
    fig.savefig(os.path.join(out, "convergence_moments.png"), dpi=130, facecolor=BG)
    plt.close(fig)

    # 2) pdf reconstruction error
    fig, a_ = plt.subplots(figsize=(6, 4.2), facecolor=BG, constrained_layout=True)
    axes_style(a_, GRID, BG)
    for i, n in enumerate(names):
        a_.plot(nc, summary[n]["L2_rel_median"], "-", marker=MK[i], color=CAT[i], lw=2, ms=6, mec=BG,
                label="Kn %g" % summary[n]["kn"])
    a_.set_xscale("log")
    a_.set_xticks(nc)
    a_.set_xticklabels([str(v) for v in nc])
    a_.set_xlabel("Hermite coefficients ($k^3$)")
    a_.set_ylabel("relative L2 error of the pdf\n(median over stations)")
    a_.legend(frameon=False, fontsize=8)
    a_.set_title("Hermite reconstruction of the 3D distribution", fontsize=11)
    fig.savefig(os.path.join(out, "convergence_pdf.png"), dpi=130, facecolor=BG)
    plt.close(fig)

    # 3) per-Kn profiles around the cylinder for each k
    for n in names:
        sm = summary[n]
        ang = np.array(sm["angle_deg"])
        o = np.argsort(ang)
        fig, ax = plt.subplots(1, 4, figsize=(16, 4.4), facecolor=BG, constrained_layout=True)
        for j, q in enumerate(QS):
            a_ = ax[j]
            axes_style(a_, GRID, BG)
            hv = np.array(sm[q]["herm"])
            for i in range(hv.shape[0]):
                a_.plot(ang[o], hv[i][o], "-", color=ORD[i], lw=1.6, label="%d coef." % nc[i])
            a_.plot(ang[o], np.array(sm[q]["dsmc"])[o], "-", color=INK, lw=2.4, label="DSMC surface")
            a_.plot(ang[o], np.array(sm[q]["dist"])[o], "o", color="#eb6834", ms=5, mec=BG, mew=1.0,
                    label="sampled distribution")
            a_.set_title(titles[q], fontsize=11)
            a_.set_xlabel("$\\Phi$ from stagnation [deg]")
            a_.set_xticks([-180, -90, 0, 90, 180])
        ax[0].legend(frameon=False, fontsize=7.5, loc="upper left")
        fig.suptitle("%s (Kn %g): Hermite moments vs number of coefficients" % (n, sm["kn"]), color=INK)
        fig.savefig(os.path.join(out, "profiles_%s.png" % n), dpi=130, facecolor=BG)
        plt.close(fig)
    print("wrote plots in", out)


if __name__ == "__main__":
    main()
