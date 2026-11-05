#!/usr/bin/env python3
"""Rotational wall energy flux via T_rot,in on one case (docs/handoffs/rotational_target_handoff.md).

    python3 scripts/rot_check.py [--sparta S] [--aerof R] [--set stage3_00_thin] [--key v1_K4]

Also imported by scripts/case_gates.py (compute()).

Needs the stage-3 set sampled with the fix's erot moments and <R>/targets.json built on it
(scripts/case_targets.py --set <set>). Per station:
  task 1  T_rot,in(surf)  = T_w + erot / (k nflux_incident)        SPARTA compute surf over the window
          (erot = etot - ke, exact with vibration off; sums over the station's hit wall elements)
  task 2  T_rot,in(stat)  = (S w|v_n| e_rot / S w|v_n|)_in / k       station moments, species summed
          theta_r         = (T_rot,in(stat) - T_cfd) / T_cfd
  q_rot (DSMC Gamma_in)   = Gamma_in(stat) k (T_rot,in(stat) - T_w)
  q_rot (deployed)        = reconstruct.flux.q_rot_from_theta(theta_r, T_cfd, Gamma_in(Hermite B), T_w)
  q_w (deployed)          = q_trans(Hermite B: e_in - 2 k T_w Gamma_in) + q_rot (deployed)
compared with SPARTA surface erot and etot. Errors: |Ch difference| as % of peak |Ch_total| (DSMC etot).
Writes <R>/rot_test.json and <R>/rot_test.png.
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
from rarefied.reconstruct import flux as F  # noqa: E402
from rarefied.sparta import stage2, stations as S_  # noqa: E402

K_B = 1.380649e-23
SCR = os.environ.get("SCRATCH", "")


def kappa_limited(meta, P):
    """{station: thinned by the stage-3 curvature limit}. Sets written since L27 store the flag; older
    curvature-limited sets (stage3_00_thin_k*) are rebuilt from the stored lambda, delta and rule."""
    st = meta["stations"]
    if all("kappa_limited" in sm for sm in st):
        return {sm["station"]: bool(sm["kappa_limited"]) for sm in st}
    if not meta.get("kappa_c"):
        return {sm["station"]: False for sm in st}
    d = np.asarray(meta["delta_m"])
    dl = np.asarray(meta.get("delta_lambda_m") or np.maximum(np.minimum(
        meta["c_lambda"] * np.asarray(meta["lambda_wall_m"]), meta["cap_L"] * np.ptp(P, axis=0).max()),
        meta.get("delta_floor_m", 0.0)))
    return {sm["station"]: bool(np.any(d[S_.station_segments(sm, len(P))] <
                                       dl[S_.station_segments(sm, len(P))] * (1 - 1e-9))) for sm in st}


def compute(D, R, set_="stage3_00_thin", key="v1_K4", tag=""):
    """Per-station rotational check rows and the summary (see the module docstring)."""
    row = json.load(open(os.path.join(D, "case.json")))["row"]
    meta = json.load(open(os.path.join(D, "out", set_, "stations.json")))
    tj = json.load(open(os.path.join(R, "targets%s.json" % tag)))
    if tj.get("station_set") != set_:
        raise SystemExit("targets.json is for set %s, not %s" % (tj.get("station_set"), set_))
    tg = {t["station"]: t for t in tj["stations"]}
    cfd = {c["station"]: c for c in json.load(open(os.path.join(R, "cfd_stations%s.json" % tag)))["stations"]}
    cg = json.load(open(os.path.join(D, "case_gas.json")))
    P = stage2.read_surf(os.path.join(D, cg["surf"]))
    seglen = np.linalg.norm(np.roll(P, -1, axis=0) - P, axis=1)
    S, nd = HSC.surf_window(os.path.join(D, "out", set_), *meta["sample_steps"])
    col = {k: i for i, k in enumerate(HSC.SURF)}
    Tw = float(row["T_wall_K"])
    e_inf = 0.5 * row["rho_inf"] * row["U_inf"] ** 3

    klim = kappa_limited(meta, P)
    rows = []
    for sm in meta["stations"]:
        k = sm["station"]
        t, c = tg[k], cfd[k]
        seg = S_.station_segments(sm, len(P))
        hit = seg[S[seg, col["n"]] > 0]
        L = seglen[hit]
        nfi = float((S[hit, col["nflux_incident"]] * L).sum() / L.sum())
        ke = float((S[hit, col["ke"]] * L).sum() / L.sum())
        et = float((S[hit, col["etot"]] * L).sum() / L.sum())
        erot = et - ke
        nh, th = np.array(sm["normal"]), np.array(sm["tangent"])
        trac = np.array([((S[hit, col["px"]] + S[hit, col["shx"]]) * L).sum(), ((S[hit, col["py"]] + S[hit, col["shy"]]) * L).sum()]) / L.sum()
        q_inf, p_inf = 0.5 * row["rho_inf"] * row["U_inf"] ** 2, row["n_inf"] * K_B * row["T_inf_K"]
        T_surf = Tw + erot / (K_B * nfi)
        r = t["rot"]
        T_cfd = t["ref"]["T_cfd"]
        T_stat = r["T_rot_in"]
        theta = (T_stat - T_cfd) / T_cfd
        q_rot_dsmc = r["Gamma_in"] * K_B * (T_stat - Tw)
        mo = t["B"][key]["moments"]                   # Hermite (B) with the CFD density (contract)
        G_B = mo["Gin"]
        q_rot_dep = F.q_rot_from_theta(theta, T_cfd, G_B, Tw)
        q_trans = mo["e_in"] - 2 * K_B * Tw * G_B
        rows.append({"station": k, "phi": S_.station_angle_deg(P, seg), "windward": S_.windward(sm),
                     "T_cfd": T_cfd, "T_rot_in_surf": T_surf, "T_rot_in_stat": T_stat, "theta_r": theta,
                     "Gamma_in_surf": nfi, "Gamma_in_stat": r["Gamma_in"], "Gamma_in_B": G_B,
                     "Ch_rot_dsmc": erot / e_inf, "Ch_trans_dsmc": ke / e_inf, "Ch_total_dsmc": et / e_inf,
                     "Ch_rot_stat": q_rot_dsmc / e_inf, "Ch_rot_dep": q_rot_dep / e_inf,
                     "Ch_trans_B": q_trans / e_inf, "Ch_total_dep": F.q_wall_total(q_trans, q_rot_dep) / e_inf,
                     "Cp_dsmc": (-float(trac @ nh) - p_inf) / q_inf, "Cp_B": (mo["pn"] - p_inf) / q_inf,
                     "Cf_dsmc": -float(trac @ th) / q_inf, "Cf_B": mo["pt"] / q_inf,
                     "corner": bool(sm.get("corner", False)), "kappa_limited": klim[k]})
    rows.sort(key=lambda x: x["phi"])
    # per-station sampling noise of the station-side values (batch-means blocks, targets_noise.json, L28)
    npath = os.path.join(R, "targets_noise%s.json" % tag)
    nz = {x["station"]: x["var"] for x in json.load(open(npath))["stations"]} if os.path.exists(npath) else {}
    sq = lambda v: float(np.sqrt(v)) if v is not None and np.isfinite(v) and v >= 0 else float("nan")
    for x in rows:
        v = nz.get(x["station"], {})
        x["sigma_Cp"], x["sigma_Cf"] = sq(v.get("derived.Cp_B")), sq(v.get("derived.Cf_B"))
        x["sigma_Ch_total"] = sq(v.get("derived.Ch_total_B"))
        x["sigma_Ch_rot"] = sq(v.get("rot.q_rot")) / e_inf
        x["no_wall_hits"] = not np.isfinite(x["Gamma_in_surf"])   # no impacts in the window: surface values 0/0
    g = lambda key: np.array([x[key] for x in rows], float)
    phi, wind = g("phi"), g("windward").astype(bool)
    nmax = lambda a: float(np.nanmax(a)) if np.isfinite(a).any() else float("nan")   # NaN-safe max
    pk = nmax(np.abs(g("Ch_total_dsmc")))
    pk_rot = nmax(np.abs(g("Ch_rot_dsmc")))
    err = lambda a_, b_, p_=None: 100 * np.abs(g(a_) - g(b_)) / (pk if p_ is None else p_)
    corner = g("corner").astype(bool)
    klm = g("kappa_limited").astype(bool)
    hits = ~g("no_wall_hits").astype(bool)
    full = ~corner & ~klm                  # lambda-rule stations: the Cf / Ch gates (L27)
    mx = lambda e, m: nmax(e[m]) if m.any() else float("nan")
    cpk = lambda q: nmax(np.abs(g(q + "_dsmc")))
    wmax = lambda q, m: mx(100 * np.abs(g(q + "_B") - g(q + "_dsmc")) / cpk(q), wind & m)

    def gate(a_, b_, sig, peak, m, zmax=3.0):
        """Noise-aware gate value (readiness L29): the largest error (% of `peak`) among the stations in m whose
        error is significant, |error| > zmax sigma (sigma unknown counts as significant); also the raw max."""
        d = np.abs(g(a_) - g(b_))
        e = 100 * d / peak
        ok = m & np.isfinite(e)
        z = d / g(sig)
        sig_ = ok & ~(z <= zmax)
        i = int(np.nanargmax(np.where(ok, e, np.nan))) if ok.any() else None
        return {"significant_max": mx(e, sig_) if sig_.any() else (0.0 if ok.any() else float("nan")),
                "raw_max": mx(e, ok), "worst_station": rows[i]["station"] if i is not None else None,
                "worst_z": float(z[i]) if i is not None else float("nan"), "n": int(ok.sum()),
                "zmax": zmax, "peak": peak}

    W = lambda k_: float(np.nansum(g(k_)[wind]))
    summ = {
        "peak_abs_Ch_total": pk, "peak_abs_Ch_rot": pk_rot,
        "n_no_wall_hits": int((~hits).sum()), "noise_file": os.path.basename(npath) if nz else None,
        # target gates (case_gates): noise-aware, NaN-safe; Cp over the windward non-corner stations, Cf over the
        # windward lambda-rule ones; q_rot (% of max(peak |Ch_rot|, peak |Ch_total|)) and q_total (% of peak |Ch_total|) over the
        # non-corner lambda-rule stations (L27, L29)
        "gates": {"Cp": gate("Cp_B", "Cp_dsmc", "sigma_Cp", cpk("Cp"), wind & ~corner & hits),
                  "Cf": gate("Cf_B", "Cf_dsmc", "sigma_Cf", cpk("Cf"), wind & full & hits),
                  # % of max(peak |Ch_rot|, peak |Ch_total|): hot walls (rotation opposing translation) make the
                  # total small; cold walls make rotation small; the larger peak keeps both meaningful
                  "q_rot": gate("Ch_rot_dep", "Ch_rot_dsmc", "sigma_Ch_rot", max(pk_rot, pk), full & hits),
                  "q_total": gate("Ch_total_dep", "Ch_total_dsmc", "sigma_Ch_total", pk, full & hits)},
        # non-corner stations (as the Cp / Cf checks); corner stations (sharp vertices, readiness L24)
        # are reported apart so they do not decide the gates
        "max_err_pct": {"q_rot_stat_vs_erot": mx(err("Ch_rot_stat", "Ch_rot_dsmc"), ~corner),
                        "q_rot_dep_vs_erot": mx(err("Ch_rot_dep", "Ch_rot_dsmc"), ~corner),
                        "q_w_dep_vs_etot": mx(err("Ch_total_dep", "Ch_total_dsmc"), ~corner),
                        "q_trans_B_vs_ke": mx(err("Ch_trans_B", "Ch_trans_dsmc"), ~corner)},
        # the same over the lambda-rule stations only (excluding curvature-limited ones, which carry the
        # fixed-step-count sampling noise, L27); q_rot also as % of peak |Ch_rot| (L29)
        "max_err_pct_lambda_stations": {"q_rot_dep_vs_erot": mx(err("Ch_rot_dep", "Ch_rot_dsmc"), full),
                                        "q_rot_dep_vs_erot_of_rot_peak": mx(err("Ch_rot_dep", "Ch_rot_dsmc", pk_rot), full),
                                        "q_w_dep_vs_etot": mx(err("Ch_total_dep", "Ch_total_dsmc"), full)},
        "max_err_pct_kappa_limited": {"q_rot_dep_vs_erot": mx(err("Ch_rot_dep", "Ch_rot_dsmc"), klm & ~corner),
                                      "q_w_dep_vs_etot": mx(err("Ch_total_dep", "Ch_total_dsmc"), klm & ~corner),
                                      "Cf": wmax("Cf", klm & ~corner), "n": int((klm & ~corner).sum())},
        "B_vs_surface_windward_pct_lambda_stations": {q: wmax(q, full) for q in ("Cp", "Cf")},
        "max_err_pct_corner_stations": ({"q_rot_dep_vs_erot": mx(err("Ch_rot_dep", "Ch_rot_dsmc"), corner),
                                         "q_w_dep_vs_etot": mx(err("Ch_total_dep", "Ch_total_dsmc"), corner),
                                         "n": int(corner.sum())} if corner.any() else {"n": 0}),
        "T_rot_in_stat_vs_surf_pct": {"max_abs": nmax(np.abs(g("T_rot_in_stat") / g("T_rot_in_surf") - 1)) * 100,
                                      "windward_max_abs": nmax(np.abs(g("T_rot_in_stat")[wind] /
                                                                      g("T_rot_in_surf")[wind] - 1)) * 100},
        "windward_integrated": {"Ch_rot_dsmc": W("Ch_rot_dsmc"), "Ch_rot_stat": W("Ch_rot_stat"),
                                "Ch_rot_dep": W("Ch_rot_dep"), "Ch_total_dsmc": W("Ch_total_dsmc"),
                                "Ch_total_dep": W("Ch_total_dep"), "rot_over_trans_dsmc": W("Ch_rot_dsmc") / W("Ch_trans_dsmc")},
        # Cp, Cf, translational Ch of Hermite (B) with the CFD density, windward non-corner max, % of each peak
        "B_vs_surface_windward_pct": {q: wmax(q, ~corner) for q in ("Cp", "Cf")},
        "theta_r_range": [float(np.nanmin(g("theta_r"))), float(np.nanmax(g("theta_r")))],
        "theta_r_range_windward": [float(np.nanmin(g("theta_r")[wind])), float(np.nanmax(g("theta_r")[wind]))],
        "T_rot_minus_T_cfd_range_K": [float(np.nanmin(g("T_rot_in_stat") - g("T_cfd"))),
                                      float(np.nanmax(g("T_rot_in_stat") - g("T_cfd")))],
        "Gamma_B_over_stat_range": [float(np.nanmin(g("Gamma_in_B") / g("Gamma_in_stat"))),
                                    float(np.nanmax(g("Gamma_in_B") / g("Gamma_in_stat")))],
    }
    return rows, summ, nd, Tw


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sparta", default=os.path.join(SCR, "air_validation_v1/sparta/v08_fourier_blob_4"))
    ap.add_argument("--aerof", default=os.path.join(SCR, "air_validation_v1/aerof/v08_fourier_blob_4"))
    ap.add_argument("--set", default="stage3_00_thin_rot")
    ap.add_argument("--key", default="v1_K4")
    ap.add_argument("--tag", default="", help="targets / cfd_stations file suffix (alternative sets)")
    a = ap.parse_args()
    D, R = a.sparta, a.aerof
    rows, summ, nd, Tw = compute(D, R, a.set, a.key, a.tag)
    g = lambda key: np.array([x[key] for x in rows])
    phi, wind = g("phi"), g("windward").astype(bool)
    pk = summ["peak_abs_Ch_total"]
    print("%s, set %s: %d stations (%d windward), %d surf dumps; T_w %.0f K; errors = |dCh| as %% of peak "
          "|Ch_total| %.4f" % (os.path.basename(D), a.set, len(rows), wind.sum(), nd, Tw, pk))
    print(" st   Phi | T_rot,in surf  stat   d%%  | theta_r  T_rot-T_cfd | Ch_rot DSMC  stat  dep  (err stat/dep) |"
          " Ch_tot DSMC  dep  err | G_B/G_stat")
    for x in rows:
        print("%3d %5.0f | %7.0f %7.0f %5.1f | %6.3f  %7.0f   | %7.4f %7.4f %7.4f (%4.1f / %4.1f) | %7.4f %7.4f %4.1f |"
              " %.3f" % (x["station"], x["phi"], x["T_rot_in_surf"], x["T_rot_in_stat"],
                          100 * (x["T_rot_in_stat"] / x["T_rot_in_surf"] - 1), x["theta_r"],
                          x["T_rot_in_stat"] - x["T_cfd"], x["Ch_rot_dsmc"], x["Ch_rot_stat"], x["Ch_rot_dep"],
                          100 * abs(x["Ch_rot_stat"] - x["Ch_rot_dsmc"]) / pk,
                          100 * abs(x["Ch_rot_dep"] - x["Ch_rot_dsmc"]) / pk,
                          x["Ch_total_dsmc"], x["Ch_total_dep"], 100 * abs(x["Ch_total_dep"] - x["Ch_total_dsmc"]) / pk,
                          x["Gamma_in_B"] / x["Gamma_in_stat"]))
    print(json.dumps(summ, indent=1))
    json.dump({"rows": rows, "summary": summ, "set": a.set, "key": a.key}, open(os.path.join(R, "rot_test%s.json" % a.tag), "w"),
              indent=1, default=float)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, INK2, GRID, BG = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.2), facecolor=BG, constrained_layout=True)
    for a_ in ax:
        a_.set_facecolor(BG); a_.grid(True, color=GRID, lw=0.6); a_.set_xticks([-180, -90, 0, 90, 180])
        a_.set_xlabel("$\\Phi$ about centroid, 0 = upstream [deg]")
    a_ = ax[0]
    a_.plot(phi, g("Ch_rot_dsmc"), "-", color=INK, lw=2.2, label="DSMC surface erot")
    a_.plot(phi, g("Ch_rot_stat"), "o", color="#eb6834", ms=5, label="station moments, DSMC $\\Gamma_{in}$")
    a_.plot(phi, g("Ch_rot_dep"), "^", mfc="none", color="#1a9e77", ms=7,
            label="deployed: $\\theta_r$ + $T_{cfd}$ + Hermite-B $\\Gamma_{in}$")
    a_.set_title("$C_{h,rot}$", loc="left"); a_.legend(frameon=False, fontsize=8)
    a_ = ax[1]
    a_.plot(phi, g("Ch_total_dsmc"), "-", color=INK, lw=2.2, label="DSMC surface etot")
    a_.plot(phi, g("Ch_trans_dsmc"), "-", color=INK2, lw=1, label="DSMC surface ke (translational)")
    a_.plot(phi, g("Ch_total_dep"), "^", mfc="none", color="#1a9e77", ms=7, label="deployed: Hermite B %s + q_rot" % a.key)
    a_.plot(phi, g("Ch_trans_B"), "s", mfc="none", color="#2a78d6", ms=5, label="Hermite B translational only")
    a_.set_title("$C_{h,total}$", loc="left"); a_.legend(frameon=False, fontsize=8)
    a_ = ax[2]
    a_.plot(phi, g("T_rot_in_surf"), "-", color=INK, lw=2, label="$T_{rot,in}$ from surface (task 1)")
    a_.plot(phi, g("T_rot_in_stat"), "o", color="#eb6834", ms=5, label="$T_{rot,in}$ station moments (task 2)")
    a_.plot(phi, g("T_cfd"), "--", color="#7a5bbf", lw=1.4, label="$T_{cfd}$ (slip-jump)")
    a_.axhline(Tw, color=INK2, lw=0.8, ls=":", label="$T_w$")
    a_.set_title("incoming rotational temperature [K]", loc="left"); a_.legend(frameon=False, fontsize=8)
    fig.suptitle("%s: rotational wall energy flux via $T_{rot,in}$ (set %s; Ch = q / (rho U^3 / 2))"
                 % (os.path.basename(D), a.set), color=INK)
    out = os.path.join(R, "rot_test%s.png" % a.tag)
    fig.savefig(out, dpi=130, facecolor=BG)
    print("wrote", out)


if __name__ == "__main__":
    main()
