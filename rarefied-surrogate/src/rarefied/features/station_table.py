"""Training table: one row per (case, station) -- nondimensional inputs computable
from geometry + freestream + the CFD solve (DECISIONS M5 admissibility: nothing
from DSMC), and the DSMC-derived targets of moments.targets.

Inputs (all nondimensional):
  geometry   geo_kappa_L, geo_alpha, geo_theta_c, geo_r_c_L, nx, ny, geo_s_frac
  freestream Kn_inf, M_inf, Tw_Tinf, Re_D
  CFD local  n_w/n_inf, T_gas/T_inf, T_jump/T_inf, u_slip/U, p_w/(rho U^2),
             p_probe/(rho U^2), lam_w/L, Kn_GLL, dTdn L/T_inf, dutdn L/U,
             drhodn L/rho_inf, dpds L/(rho U^2), dTds L/T_inf,
             Cp_cfd, Cf_cfd, Ch_cfd (NS wall predictions)
Targets (CFD-density contract, M11; density = mass density, M18):
  log_density_ratio = log(rho_dsmc / rho_cfd) and the shape coefficients A_<key> (full range,
  flattened), B_in_<key>, B_out_<key> (fraction-weighted half range), w_in, w_out -- the
  factored form; A_abs_<key>, B_in_abs_<key>, B_out_abs_<key> = ratio x shape, the
  density-absolute coefficients that reproduce the DSMC fluxes with rho_cfd.
  density_ratio is kept for reference.
  theta_r = (T_rot,in - T_cfd) / T_cfd, the rotational target (one scalar per station); q_rot is rebuilt
  from it (reconstruct.flux.q_rot_from_theta), never learned directly.
Diagnostics (not inputs): station angle, the histogram's own moments, the DSMC surface values.
"""

import json
import os

import numpy as np

K_B = 1.380649e-23

INPUTS = ["geo_kappa_L", "geo_alpha", "geo_theta_c", "geo_r_c_L", "nx", "ny", "geo_s_frac",
          "Kn_inf", "M_inf", "Tw_Tinf", "Re_D",
          "n_w_ninf", "T_gas_Tinf", "T_jump_Tinf", "u_slip_U", "p_w_rhoU2", "p_probe_rhoU2", "lam_w_L",
          "Kn_GLL", "dTdn_L_Tinf", "dutdn_L_U", "drhodn_L_rhoinf", "dpds_L_rhoU2", "dTds_L_Tinf",
          "Cp_cfd", "Cf_cfd", "Ch_cfd"]


def case_rows(case_name, row, cfd, targets, L):
    """row: the case.json freestream row; cfd: cfd_stations.json; targets: targets.json."""
    rho, U, n_inf, T_inf = row["rho_inf"], row["U_inf"], row["n_inf"], row["T_inf_K"]
    q, e = 0.5 * rho * U ** 2, 0.5 * rho * U ** 3
    p_inf = n_inf * K_B * T_inf
    tg = {t["station"]: t for t in targets["stations"]}
    out = []
    for c in cfd["stations"]:
        k = c["station"]
        t = tg[k]
        r = {"case": case_name, "station": k,
             "geo_kappa_L": c["geo_kappa_L"], "geo_alpha": c["geo_alpha"], "geo_theta_c": c["geo_theta_c"],
             "geo_r_c_L": c["geo_r_c_L"], "nx": c["nx"], "ny": c["ny"], "geo_s_frac": c["geo_s_frac"],
             "Kn_inf": row["kn"], "M_inf": row["mach"], "Tw_Tinf": row["T_wall_K"] / T_inf, "Re_D": row["Re_D"],
             "n_w_ninf": c["n_w"] / n_inf, "T_gas_Tinf": c["T_gas"] / T_inf, "T_jump_Tinf": c["T_jump"] / T_inf,
             "u_slip_U": c["u_slip"] / U, "p_w_rhoU2": c["p_w"] / (rho * U ** 2),
             "p_probe_rhoU2": c["p_probe"] / (rho * U ** 2), "lam_w_L": c["lam_w"] / L, "Kn_GLL": c["Kn_GLL"],
             "dTdn_L_Tinf": c["dTdn"] * L / T_inf, "dutdn_L_U": c["dutdn"] * L / U,
             "drhodn_L_rhoinf": c["drhodn"] * L / rho, "dpds_L_rhoU2": c["dpds"] * L / (rho * U ** 2),
             "dTds_L_Tinf": c["dTds"] * L / T_inf,
             "Cp_cfd": (c["p_w"] - p_inf) / q, "Cf_cfd": -c["tau_w"] / q, "Ch_cfd": c["q_w"] / e,
             "density_ratio": t["density_ratio"], "density_ratio_noslip": t["density_ratio_noslip"],
             "log_density_ratio": float(np.log(t["density_ratio"])),
             # rotational target (rotational_target_handoff.md): theta_r = (T_rot,in - T_cfd) / T_cfd;
             # NaN for cases sampled without the fix's erot moments (argon; pre-2026-10-30 air sets)
             "theta_r": float(t["rot"]["theta_r"]) if "rot" in t and "theta_r" in t["rot"] else float("nan")}
        for key, v in t["A"].items():
            r["A_" + key] = np.array(v["coef"]).ravel()
            if "coef_abs" in v:
                r["A_abs_" + key] = np.array(v["coef_abs"]).ravel()
        for key, v in t["B"].items():
            r["B_in_" + key] = np.array(v["coef_in"]).ravel() if v["coef_in"] is not None else None
            r["B_out_" + key] = np.array(v["coef_out"]).ravel() if v["coef_out"] is not None else None
            for h in ("in", "out"):
                if "coef_%s_abs" % h in v:
                    c_ = v["coef_%s_abs" % h]
                    r["B_%s_abs_%s" % (h, key)] = np.array(c_).ravel() if c_ is not None else None
            r["w_in_" + key], r["w_out_" + key] = v["w_in"], v["w_out"]
        hm = t["hist_moments"]
        r["diag_Cp_hist"] = (hm["pn"] - p_inf) / q
        r["diag_Cf_hist"] = hm["pt"] / q
        r["diag_Ch_hist"] = hm["e"] / e
        # any shape (L11): Phi = -theta_c (0 facing upstream; the former cylinder convention),
        # windward = wall faces the flow (sin alpha_loc > 0), corner stations flagged
        r["diag_angle_deg"] = -float(np.degrees(c["geo_theta_c"]))
        r["diag_windward"] = bool(c["geo_alpha"] >= -1e-9)
        r["diag_corner"] = bool(c.get("corner", False))
        out.append(r)
    return out


def write(rows, path):
    """npz: one array per scalar column; coefficient columns as 2D arrays."""
    cols = {}
    for key in rows[0]:
        vals = [r[key] for r in rows]
        if isinstance(vals[0], np.ndarray):
            cols[key] = np.vstack([v if v is not None else np.full_like(vals[0], np.nan) for v in vals])
        else:
            cols[key] = np.array(vals)
    np.savez_compressed(path, **cols)
    with open(os.path.splitext(path)[0] + "_schema.json", "w") as f:
        json.dump({"inputs": INPUTS, "columns": {k: list(np.shape(v)) for k, v in cols.items()}}, f, indent=1)
    return path
