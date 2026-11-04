"""Training targets: Hermite coefficients of the DSMC station distributions
about the CFD base Maxwellian, in both modalities, for any gas (decisions M11, M15, M18).

Distribution: the mass-weighted station pmf f_rho of rarefied.moments.mixture (for a
single-species gas, the species pmf), with the DSMC mass density rho_dsmc.

Reference (per station, deploy-consistent: arc average of the wall-node
features of aerof.stations, which any fluid-mesh wall node also has):
    T_cfd = T_w + T_jump,  rho_cfd = m_ref p_w / (k T_cfd)  (the jump-consistent density
    at the wall pressure; the no-slip rho_w = p_w/(R T_w) is stored as rho_cfd_noslip),
    m_ref = the CFD gas's mean molecular mass (rarefied.flow.gas),
    u = (u_slip, 0, 0) in (t, n, z),
    sigma_cfd^2 = k T_cfd / m_ref (times `var_scale`, the Grad-criterion broadening).

(A) single Maxwellian: half_range.fit_full about (u, var_scale * sigma_cfd^2) for
    each K; moments by reconstruct.flux.fast_* (p_tn over the incoming half).
(B) half Maxwellian:
    incoming half about the CFD Maxwellian restricted to v_n < 0
        (mu_t = u_slip, s_t = s_z = s_n = sqrt(var_scale) sigma_cfd, mu_z = 0);
    outgoing half about the wall Maxwellian (mean 0, sigma_w^2 = k T_wall / m_ref),
        whose ideal coefficients are c_000 = 1, all others 0 -- the learned
        outgoing targets are the departures from that;
    stored as fraction-weighted coefficients w_h * C_h (w_h = fraction of the
    distribution in the half), so a near-empty half (wake) targets ~0.

Density (CFD-density contract, M11 resolution 2026-10-28): the model only sees rho_cfd, so
the stored targets are the density-absolute coefficients
    a = r c,   r = rho_dsmc / rho_cfd   (`coef_abs`, `coef_in_abs`, `coef_out_abs`),
which reproduce the DSMC fluxes with rho_cfd, in factored form: the shape c (c_000 = 1,
`coef`, `coef_in`, `coef_out`) and log r (`log_density_ratio`). `moments` are evaluated
from (rho_cfd, a) -- the contract -- and equal (rho_dsmc, c) by linearity;
`moments_shape_only` = (rho_cfd, c), i.e. what is lost without the density correction.

Fluxes are mass-based: p_nn, tau and the translational energy flux e use rho (the flux
functions get n = rho / m_ref, m = m_ref). Gin = (incoming mass flux) / m_ref, which is
the number flux for a single-species gas; Min (kg/m^2/s) is stored with the histogram moments.
e_in = the incoming half's translational energy flux (histogram and B): the wall heat flux with the
diffuse-wall closure is e_in - 2 k T_w Gin; the full two-half `e` is biased on hot walls (readiness L20).
Rotation (stage-3 files with the fix's erot sampling; rotational_target_handoff.md): `rot` = incoming
number and rotational energy fluxes, T_rot,in = <e_rot>_in / k (flux-weighted, number-weighted, species
summed), the learned target theta_r = (T_rot,in - T_cfd) / T_cfd, the DSMC check value
q_rot = Gamma_in k (T_rot,in - T_w) (diffuse wall, 2 rot dof), outgoing-half diagnostics and the erot
histograms. q_rot is NOT a target: at deployment it is rebuilt from the predicted theta_r with
reconstruct.flux.q_rot_from_theta; total Ch = translational closure + q_rot (L21).
"""

import json
import os

import numpy as np

from rarefied.flow import gas as GAS
from rarefied.io import histo_stations as H
from rarefied.moments import half_range as HR
from rarefied.moments import mixture as MX
from rarefied.reconstruct.flux import fast_heat_flux_from_3D_hermite_fit, fast_momentum_flux_from_3D_hermite_fit
from rarefied.sparta import stage2, stations as S_

K_B = 1.380649e-23
EDGE_MAX = 1e-3        # max weight fraction outside the histogram range (campaign gate, DECISIONS M20)


def _hist_moments(pmf, c, rho, m):
    T, N, Z = np.meshgrid(c, c, c, indexing="ij")
    inc = N < 0
    ke = 0.5 * (T * T + N * N + Z * Z)
    Min = rho * float((pmf * np.where(inc, -N, 0.0)).sum())
    return {"Min": Min, "Gin": Min / m,
            "pn": rho * float((pmf * N * N).sum()),
            "pt": rho * float((pmf * np.where(inc, T * N, 0.0)).sum()),
            "e": -rho * float((pmf * ke * N).sum()),
            "e_in": rho * float((pmf * np.where(inc, -ke * N, 0.0)).sum())}   # incoming half only


def check_edges(fractions, edge_max=EDGE_MAX):
    """fractions: {species: {station id: edge-bin weight fraction}} (mixture.Stations.edge_fractions).
    Raises if any exceeds edge_max (range too narrow); returns {station id: worst over species}."""
    worst = {}
    for sp, f in fractions.items():
        for k, v in f.items():
            worst[k] = max(worst.get(k, 0.0), v)
    bad = {k: v for k, v in worst.items() if v > edge_max}
    if bad:
        raise ValueError("histogram range too narrow: %d stations above edge weight %.0e (worst %d: %.2e)"
                         % (len(bad), edge_max, max(bad, key=bad.get), max(bad.values())))
    return worst


def _full_moments(fit, rho, m):
    n = rho / m
    return {"pn": fast_momentum_flux_from_3D_hermite_fit(1, 1, fit, n, m_spec=m),
            "pt": fast_momentum_flux_from_3D_hermite_fit(0, 1, fit, n, m_spec=m),
            "e": -fast_heat_flux_from_3D_hermite_fit(fit, n, m_spec=m)}


def _scaled(h, r):
    return None if h is None else {**h, "w": r * h["w"]}


def build(sparta_case, cfd_json, station_set="stage3_00_thin", Ks=(3, 4, 5), var_scale=(1.0, 2.0),
          edge_max=EDGE_MAX, block=None):
    """Targets for every station of one case. Returns a list of dicts. `block` = k: from batch-means
    block k alone (sets with n_blocks > 1; scripts/block_noise.py)."""
    cfd = json.load(open(cfd_json))
    gs = GAS.get(cfd["flow"].get("gas", "argon"))
    m = gs.m_mean
    crow = {r["station"]: r for r in cfd["stations"]}
    T_wall = float(cfd["flow"]["wall_temperature"])
    out_dir = os.path.join(sparta_case, "out", station_set)
    meta = json.load(open(os.path.join(out_dir, "stations.json")))
    mix = MX.Stations(out_dir, meta, sparta_case, block=block)
    c = H.centers(mix.hdr)
    edge = check_edges(mix.edge_fractions(), edge_max)
    cg = json.load(open(os.path.join(sparta_case, "case_gas.json")))
    if cg["gas"] != gs.name:
        raise ValueError("DSMC gas %s but CFD gas %s" % (cg["gas"], gs.name))
    P = stage2.read_surf(os.path.join(sparta_case, cg["surf"]))
    geo = {g["index"]: g for g in S_.read_station_file(os.path.join(sparta_case, meta["station_file"]))}
    rows = []
    for sm in meta["stations"]:
        k = sm["station"]
        cr = crow[k]
        d = mix.station(k, S_.gas_area(geo[k], P))
        pmf, rho_d = d["pmf"], d["rho"]
        u_s, T_c = cr["u_slip"], cr["T_gas"]
        rho_c = m * cr["p_w"] / (K_B * T_c)
        r = rho_d / rho_c
        sig2 = K_B * T_c / m
        sig_w = np.sqrt(K_B * T_wall / m)
        row = {"station": k, "edge_fraction": edge[k], "gas": gs.name, "m_ref": m,
               "rho_dsmc": rho_d, "rho_cfd": rho_c, "density_ratio": r, "log_density_ratio": float(np.log(r)),
               "rho_cfd_noslip": cr["rho_w"], "density_ratio_noslip": rho_d / cr["rho_w"],
               "n_dsmc": d["n"], "n_cfd": rho_c / m, "m_mix_dsmc": d["m_mix"],
               "n_species_dsmc": d["n_species"], "raw_species": d["raw_species"],
               "ref": {"u_slip": u_s, "T_cfd": T_c, "T_wall": T_wall},
               "hist_moments": _hist_moments(pmf, c, rho_d, m), "A": {}, "B": {}}
        if "rot" in d:
            # rotational wall energy flux, diffuse wall (2 rot dof): q_rot = E_rot,in - Gamma_in k T_w;
            # T_rot,in = flux-weighted <erot>_in / k (the learnable scalar, with T_cfd as its base)
            ri, ro = d["rot"]["in"], d["rot"]["out"]
            row["rot"] = {"Gamma_in": ri["Gamma"], "E_rot_in": ri["E_rot"], "T_rot_in": ri["erot_flux_mean_K"],
                          "T_rot_in_over_T_cfd": ri["erot_flux_mean_K"] / T_c,
                          "theta_r": (ri["erot_flux_mean_K"] - T_c) / T_c,     # the learned rotational target
                          "q_rot": ri["E_rot"] - ri["Gamma"] * K_B * T_wall,
                          "T_rot_out": ro["erot_flux_mean_K"], "erot_mean_in_K": ri["erot_mean_K"],
                          "erot_mean_out_K": ro["erot_mean_K"], "E_vib_in": ri["E_vib"],
                          "ehist_in": d["rot"]["ehist"][0].tolist(), "ehist_out": d["rot"]["ehist"][1].tolist(),
                          "emax_K": d["rot"]["emax_K"]}
        for vs in var_scale:
            for K in Ks:
                key = "v%g_K%d" % (vs, K)
                fit = HR.fit_full(pmf, c, (u_s, 0.0, 0.0), (vs * sig2,) * 3, K)
                fit_abs = {**fit, "terms": r * fit["terms"]}
                row["A"][key] = {"coef": fit["terms"].tolist(), "coef_abs": fit_abs["terms"].tolist(),
                                 "moments": _full_moments(fit_abs, rho_c, m),
                                 "moments_shape_only": _full_moments(fit, rho_c, m)}
                s = np.sqrt(vs * sig2)
                sw = np.sqrt(vs) * sig_w
                hi = HR.fit_half(pmf, c, c < 0, -1.0, K, (u_s, s, 0.0, s, s))
                ho = HR.fit_half(pmf, c, c > 0, +1.0, K, (0.0, sw, 0.0, sw, sw))
                hi_a, ho_a = _scaled(hi, r), _scaled(ho, r)
                row["B"][key] = {
                    "coef_in": (hi["w"] * hi["C"]).tolist() if hi else None,
                    "coef_out": (ho["w"] * ho["C"]).tolist() if ho else None,
                    "coef_in_abs": (hi_a["w"] * hi_a["C"]).tolist() if hi else None,
                    "coef_out_abs": (ho_a["w"] * ho_a["C"]).tolist() if ho else None,
                    "w_in": hi["w"] if hi else 0.0, "w_out": ho["w"] if ho else 0.0,
                    "moments": HR.half_fluxes(hi_a, ho_a, rho_c / m, m),
                    "moments_shape_only": HR.half_fluxes(hi, ho, rho_c / m, m)}
        rows.append(row)
    return rows
