#!/usr/bin/env python3
"""Rebuild Cp, Cf and Ch on the held-out stations from the GPs trained by scripts/gp_train.py.

    source env_gp.sh
    srun -p cfarhat -N 1 -c 4 --mem=16G -t 00:30:00 python3 scripts/gp_fluxes.py --tag smooth4

Per held-out station, four versions of each wall quantity:
  DSMC    the truth: moments of the DSMC station histogram (targets.json `hist_moments`, `rot.q_rot`)
  NS      the uncorrected CFD wall values (Cp_cfd, Cf_cfd, Ch_cfd)
  oracle  the TRUE ten coefficients and theta_r through the deployed closure below: the best the method
          can do, so oracle - DSMC is the closure error and GP - oracle is the learning error
  GP      the PREDICTED coefficients through the same closure, with a Monte Carlo band (independent normal
          draws from each GP's predictive distribution; correlations between targets are ignored)

The deployed closure (DECISIONS M2, M11, M18; scripts/rot_check.py, scripts/base_only_check.py):
  incoming half   f_in = sum a_klm p_k(xi) q_l(x) p_m(zeta) about the CFD half-Maxwellian
                  (mu_t = u_slip, s = sqrt(k T_cfd / m)); a = exp(log density ratio) x shape coefficients,
                  evaluated with the CFD number density n_cfd = rho_cfd / m
  outgoing half   diffuse wall: a half-Maxwellian at T_w re-emitting Gamma_out = Gamma_in
  Cp = (p_n,in + Gamma_in m s_w sqrt(pi/2) - p_inf) / q_inf       (s_w = sqrt(k T_w / m))
  Cf = p_t,in / q_inf                                             (the wall re-emits no mean shear)
  Ch = (e_in - 2 k T_w Gamma_in + q_rot) / e_inf,  q_rot = Gamma_in k (T_cfd (1 + theta_r) - T_w)

Errors are reported as % of each case's peak |DSMC| value (the convention of the campaign gates), over the
stations the GPs predict (density ratio < 10, the training filter). DSMC and NS are also kept at the other
stations of each held-out case (lee side), so the figures show the whole surface.

Each station also gets its position:
  x, y      the length-weighted midpoint of its wall segments; x/c along the freestream (+x), from the most
            upstream to the most downstream wall point
  surface   upper / lower: the two wall branches between those points (upper has the larger mean y)
  phi       angle about the body centroid [deg], 0 facing upstream (= -theta_c, sparta.stations.station_angle_deg)
  phi_s     arc-length angle [deg] = 360 (s - s_0) / s_tot, wrapped to [-180, 180), s_0 the most upstream wall
            point, same sense as phi. Equal to phi on a circle, and monotonic along any wall (phi is not on a
            concave wall).

Outputs in <root>/gp/<tag>/fluxes/: fluxes.npz (one row per station), summary.json.
Figures: scripts/figures/fig_gp_surface_fluxes.py.
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gp_train as GT  # noqa: E402
from rarefied.moments import half_range as HR  # noqa: E402
from rarefied.reconstruct.flux import q_rot_from_theta  # noqa: E402
from rarefied.sparta import stage2, stations as S_  # noqa: E402

K_B = 1.380649e-23
K = 4                      # Hermite terms per axis (v1_K4)
N_SAMPLES = 400            # Monte Carlo draws for the GP band
COEFS = {t: idx for t, idx in GT.TARGETS.items() if idx is not None}
QUANTITIES = ("Cp", "Cf", "Ch")


# ----------------------------------------------------------------------------------------------------------
# 1. The deployed flux closure
# ----------------------------------------------------------------------------------------------------------
def incoming_moment(C, tables, pt, pn, pz):
    """int v_t^pt v_n^pn v_z^pz f_in over the incoming half (v_n < 0), per unit number density.
    C: (..., K, K, K) density-absolute, fraction-weighted coefficients; tables = (At, Bn, Az), the 1D
    integrals of each basis function against v^p (moments.half_range). Works on a batch of samples."""
    At, Bn, Az = tables
    return (-1.0) ** pn * np.einsum("...abc,a,b,c->...", C, At[:, pt], Bn[:, pn], Az[:, pz])


def wall_fluxes(C, theta_r, st, case):
    """Cp, Cf, Ch from coefficients C and theta_r at one station (st: the station's reference state)."""
    m, n = st["m"], st["n_cfd"]
    M = lambda pt, pn, pz: incoming_moment(C, st["tables"], pt, pn, pz)
    Gin = -n * M(0, 1, 0)                                           # incoming number flux, > 0
    pn_in = m * n * M(0, 2, 0)                                      # incoming normal momentum flux
    pt_in = m * n * M(1, 1, 0)                                      # incoming shear
    e_in = -0.5 * m * n * (M(2, 1, 0) + M(0, 3, 0) + M(0, 1, 2))   # incoming translational energy flux
    s_w = np.sqrt(K_B * st["T_w"] / m)
    pn = pn_in + Gin * m * s_w * np.sqrt(np.pi / 2)                # + diffuse re-emission at T_w
    q_trans = e_in - 2 * K_B * st["T_w"] * Gin
    q_rot = q_rot_from_theta(theta_r, st["T_cfd"], Gin, st["T_w"])
    return {"Cp": (pn - case["p_inf"]) / case["q_inf"], "Cf": pt_in / case["q_inf"],
            "Ch": (q_trans + q_rot) / case["e_inf"]}


def station_state(t):
    """Reference state of the CFD half-Maxwellian at one station (from targets.json)."""
    m, T_cfd, u_s = t["m_ref"], t["ref"]["T_cfd"], t["ref"]["u_slip"]
    s = np.sqrt(K_B * T_cfd / m)
    return {"m": m, "n_cfd": t["rho_cfd"] / m, "T_cfd": T_cfd, "T_w": t["ref"]["T_wall"], "u_slip": u_s,
            "tables": (HR._full_table(K, u_s, s), HR._half_table(K, s), HR._full_table(K, 0.0, s))}


def coefficient_array(values, log_ratio, u_slip):
    """The 4x4x4 density-absolute coefficient array from the ten flow-aligned shape coefficients.
    values: {target: array (S,)}; the odd-tangential ones are turned back to the station frame."""
    S = np.shape(log_ratio)
    C = np.zeros(S + (K, K, K))
    sign = 1.0 if u_slip >= 0 else -1.0
    for t, (i, j, k) in COEFS.items():
        C[..., i, j, k] = np.exp(log_ratio) * (sign if i % 2 else 1.0) * values[t]
    return C


def station_geometry(root, case):
    """{station: (x, y, x/c, surface)} from the SPARTA wall polyline and the station segments."""
    D = os.path.join(root, "sparta", case)
    meta = json.load(open(os.path.join(D, "out", "stage3_00_thin", "stations.json")))
    P = stage2.read_surf(os.path.join(D, json.load(open(os.path.join(D, "case_gas.json")))["surf"]))
    n = len(P)
    mid, seg_len = 0.5 * (P + np.roll(P, -1, axis=0)), np.linalg.norm(np.roll(P, -1, axis=0) - P, axis=1)
    i_le, i_te = int(np.argmin(P[:, 0])), int(np.argmax(P[:, 0]))
    on_a = lambda i: (i - i_le) % n < (i_te - i_le) % n          # wall branch from the LE point to the TE point
    branch_a = np.array([on_a(i) for i in range(n)])
    upper_is_a = P[branch_a, 1].mean() > P[~branch_a, 1].mean()
    chord = P[i_te, 0] - P[i_le, 0]
    s_node = np.r_[0.0, np.cumsum(seg_len)[:-1]]                       # arc length at each wall point
    s_tot = seg_len.sum()
    s_mid = s_node + 0.5 * seg_len
    out = {}
    for sm in meta["stations"]:
        segs = S_.station_segments(sm, n)
        x, y = np.average(mid[segs], axis=0, weights=seg_len[segs])
        a = on_a(int(segs[len(segs) // 2]))
        # arc position: unwrap the station's segments around s_le, then the length-weighted mean
        ds = (s_mid[segs] - s_node[i_le] + 0.5 * s_tot) % s_tot - 0.5 * s_tot
        phi_s = 360.0 * float(np.average(np.unwrap(ds * 2 * np.pi / s_tot) * s_tot / (2 * np.pi),
                                         weights=seg_len[segs])) / s_tot
        out[sm["station"]] = (float(x), float(y), float((x - P[i_le, 0]) / chord),
                              "upper" if a == upper_is_a else "lower", phi_s)
    return out


# ----------------------------------------------------------------------------------------------------------
# 2. Main
# ----------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=os.path.expandvars("$SCRATCH/air_campaign_v2"))
    ap.add_argument("--tag", default="smooth4", help="gp/<tag> directory written by gp_train.py")
    a = ap.parse_args()
    gdir = os.path.join(a.root, "gp", a.tag)
    out = os.path.join(gdir, "fluxes")
    os.makedirs(out, exist_ok=True)
    P = np.load(os.path.join(gdir, "test_predictions.npz"))
    needed = list(COEFS) + ["log_density_ratio", "theta_r"]

    # GP predictions keyed by (case, station); keep the stations every target predicted
    pred = {}
    for t in needed:
        for c, s, mu, sd in zip(P[t + "_case"], P[t + "_station"], P[t + "_mu"], P[t + "_sd"]):
            pred.setdefault((str(c), int(s)), {})[t] = (mu, sd)
    keys = sorted(k for k, v in pred.items() if len(v) == len(needed))
    print("%d held-out stations with all %d targets predicted, %d cases"
          % (len(keys), len(needed), len({c for c, _ in keys})))

    rng = np.random.default_rng(0)
    rows = []
    nan = {q: np.nan for q in QUANTITIES}
    for case in sorted({c for c, _ in keys}):
        row = json.load(open(f"{a.root}/sparta/{case}/case.json"))["row"]
        cs = {"q_inf": 0.5 * row["rho_inf"] * row["U_inf"] ** 2, "e_inf": 0.5 * row["rho_inf"] * row["U_inf"] ** 3,
              "p_inf": row["n_inf"] * K_B * row["T_inf_K"]}
        tg = {t["station"]: t for t in json.load(open(f"{a.root}/aerof/{case}/targets.json"))["stations"]}
        cfd = {c["station"]: c for c in json.load(open(f"{a.root}/aerof/{case}/cfd_stations.json"))["stations"]}
        geo = station_geometry(a.root, case)
        for k in sorted(tg):
            t, st, c = tg[k], station_state(tg[k]), cfd[k]

            # DSMC truth, from the station histogram's own moments (every station)
            hm = t["hist_moments"]
            q_rot = t.get("rot", {}).get("q_rot", np.nan)
            dsmc = {"Cp": (hm["pn"] - cs["p_inf"]) / cs["q_inf"], "Cf": hm["pt"] / cs["q_inf"],
                    "Ch": (hm["e_in"] - 2 * K_B * st["T_w"] * hm["Gin"] + q_rot) / cs["e_inf"]}
            # NS, the uncorrected CFD wall values (station_table definitions; every station)
            ns = {"Cp": (c["p_w"] - cs["p_inf"]) / cs["q_inf"], "Cf": -c["tau_w"] / cs["q_inf"],
                  "Ch": c["q_w"] / cs["e_inf"]}

            oracle, gp, gp_sd, ten_vs_64 = nan, nan, nan, np.nan
            predicted = (case, k) in pred and len(pred[(case, k)]) == len(needed)
            if predicted:
                p = pred[(case, k)]
                # oracle: the true coefficients (all 64 and only the ten must agree; checked below)
                C_all = np.array(t["B"][GT.KEY]["coef_in_abs"])
                C_ten = np.zeros_like(C_all)
                for (i, j, l) in COEFS.values():
                    C_ten[i, j, l] = C_all[i, j, l]
                oracle = wall_fluxes(C_ten, t["rot"]["theta_r"], st, cs)
                full = wall_fluxes(C_all, t["rot"]["theta_r"], st, cs)
                ten_vs_64 = max(abs(oracle[q] - full[q]) / max(abs(full[q]), 1e-30) for q in QUANTITIES)
                # GP: predicted mean, and a Monte Carlo band from independent draws
                mean = {q: v[0] for q, v in p.items()}
                gp = wall_fluxes(coefficient_array(mean, mean["log_density_ratio"], st["u_slip"]),
                                 mean["theta_r"], st, cs)
                draw = {q: v[0] + v[1] * rng.standard_normal(N_SAMPLES) for q, v in p.items()}
                mc = wall_fluxes(coefficient_array(draw, draw["log_density_ratio"], st["u_slip"]),
                                 draw["theta_r"], st, cs)
                gp_sd = {q: float(np.std(mc[q])) for q in QUANTITIES}
            x, y, x_c, surface, phi_s = geo[k]
            rows.append({"case": case, "station": k, "family": row["family"], "kn": row["kn"], "mach": row["mach"],
                         "T_wall": row["T_wall_K"], "predicted": predicted, "density_ratio": t["density_ratio"],
                         "flow_sign": 1.0 if c["u_slip"] >= 0 else -1.0,
                         "x": x, "y": y, "x_c": x_c, "surface": surface,
                         "phi": -float(np.degrees(c["geo_theta_c"])), "phi_s": phi_s,
                         **{q + "_dsmc": dsmc[q] for q in QUANTITIES}, **{q + "_ns": ns[q] for q in QUANTITIES},
                         **{q + "_oracle": oracle[q] for q in QUANTITIES},
                         **{q + "_gp": gp[q] for q in QUANTITIES},
                         **{q + "_gp_sd": gp_sd[q] for q in QUANTITIES}, "ten_vs_64": ten_vs_64})
    print("check: the ten coefficients reproduce all 64 to a relative %.1e (should be round-off)"
          % np.nanmax([r["ten_vs_64"] for r in rows]))
    # phi_s in the same sense as phi (the wall may run either way around the centroid)
    for case in {r["case"] for r in rows}:
        rr = [r for r in rows if r["case"] == case]
        sel = [r for r in rr if abs(r["phi"]) < 90 and abs(r["phi_s"]) < 90]
        if np.corrcoef([r["phi"] for r in sel], [r["phi_s"] for r in sel])[0, 1] < 0:
            for r in rr:
                r["phi_s"] = -r["phi_s"]
        for r in rr:
            r["phi_s"] = (r["phi_s"] + 180.0) % 360.0 - 180.0
    all_rows, rows = rows, [r for r in rows if r["predicted"]]   # metrics over the predicted stations

    # ---- errors as % of each case's peak |DSMC|
    col = lambda key: np.array([r[key] for r in rows], float)
    cases = np.array([r["case"] for r in rows])
    peak = {q: np.array([np.max(np.abs(col(q + "_dsmc")[cases == c])) for c in cases]) for q in QUANTITIES}
    summary = {"tag": a.tag, "n_stations": len(rows), "n_cases": len(set(cases)), "metrics": {}}
    print("\nerror, % of each case's peak |DSMC| (median / 90th percentile / max), and R^2 over all stations")
    print("  %-3s %-7s %24s %8s" % ("", "", "median / p90 / max", "R^2"))
    for q in QUANTITIES:
        y = col(q + "_dsmc")
        for src in ("ns", "oracle", "gp"):
            e = 100 * np.abs(col(q + "_" + src) - y) / peak[q]
            r2 = 1 - np.sum((col(q + "_" + src) - y) ** 2) / np.sum((y - y.mean()) ** 2)
            summary["metrics"]["%s_%s" % (q, src)] = {"median_pct": float(np.median(e)), "p90_pct": float(np.percentile(e, 90)),
                                                       "max_pct": float(e.max()), "r2": float(r2)}
            print("  %-3s %-7s %7.2f / %6.2f / %6.1f %8.3f" % (q, src, np.median(e), np.percentile(e, 90), e.max(), r2))
        inside = np.abs(col(q + "_gp") - y) <= 1.96 * col(q + "_gp_sd")
        summary["metrics"][q + "_gp"]["coverage95"] = float(inside.mean())
        print("  %-3s GP 95 %% band covers DSMC at %.1f %% of stations" % (q, 100 * inside.mean()))
    print("\nGP error by family, median % of peak (Cp / Cf / Ch)")
    fams = np.array([r["family"] for r in rows])
    for f in sorted(set(fams)):
        m = fams == f
        med = [np.median(100 * np.abs(col(q + "_gp") - col(q + "_dsmc"))[m] / peak[q][m]) for q in QUANTITIES]
        print("  %-14s %2d cases  %6.2f / %6.2f / %6.2f" % (f, len(set(cases[m])), *med))

    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1)
    np.savez_compressed(os.path.join(out, "fluxes.npz"),
                        **{k: np.array([r[k] for r in all_rows]) for k in all_rows[0]})
    print("\nsaved to", out)


if __name__ == "__main__":
    main()
