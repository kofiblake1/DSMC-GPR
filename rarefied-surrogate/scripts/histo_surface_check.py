#!/usr/bin/env python3
"""Station distributions -> wall coefficients, compared with the DSMC surface.

Follows the original manual postprocessing (rarefied.moments.pipeline.
calculate_and_compare_moments, the "dist" vs "dsmc" columns; the Hermite fit
is not done here) and its flux functions (rarefied.reconstruct.flux):

  distribution: the station's 3D histogram (v_t, v_n, v_z; n = outward wall
    normal), interior bins, as a pmf on the bin-centre grid (cell-weighted
    counts: SPARTA runs here use per-cell weighting);
  density n_i: mean grid nrho of the cells whose centres lie in the station
    (stage-3 grid dumps over the sampling window), as the original's
    per-region grid dump;
  p_n  = m n_i sum pdf v_n^2            (momentum_flux_from_3d_distribution(1, 1))
  p_t  = m n_i sum_{v_n<0} pdf v_t v_n  (momentum_flux_from_3d_distribution(0, 1):
         incoming half only -- a fully diffuse wall re-emits no mean tangential
         momentum, so wall shear = incident tangential momentum flux)
  e    = -n_i sum pdf (m v^2 / 2) v_n   (-heat_flux_from_3D_distribution()[1])
  DSMC: surface elements of the station with hits (n > 0), averaged over the
    sampling window; traction (px + shx, py + shy) rotated into (t, n):
    p_n = -traction . n, p_t = -traction . t, e = ke.

Coefficients (Lofthouse; docs/handoffs/argon_cylinder.md section 7):
  C_p = (p_n - p_inf) / q_inf, C_f = p_t / q_inf, C_h = e / (rho U^3 / 2), q_inf = rho U^2 / 2.
(The notebook plotted p_n / q_inf; p_inf / q_inf = 0.012 here.) Also the incident
number flux n_i sum_{v_n<0} pdf (-v_n) vs nflux_incident. Errors are reported
as % of each coefficient's peak |DSMC| value, so near-zero leeward values
cannot dominate. Phi is the station angle about the body centroid (0 facing upstream),
windward = the wall faces the flow, and corner stations are reported separately (any shape).

    python3 scripts/histo_surface_check.py <case_dir> [--set stage3_00] [--plot out.png]
"""

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from rarefied.flow import gas as GAS  # noqa: E402
from rarefied.io import histo_stations as H  # noqa: E402
from rarefied.moments import mixture as MX  # noqa: E402
from rarefied.reconstruct.flux import heat_flux_from_3D_distribution, momentum_flux_from_3d_distribution  # noqa: E402
from rarefied.sparta import stage2, stations as S_  # noqa: E402

SURF = ["n", "nflux", "nflux_incident", "mflux", "fx", "fy", "press", "px", "py", "shx", "shy", "ke", "etot"]
K_B = 1.380649e-23


def window_files(out, pattern, s0, s1):
    fs = [f for f in glob.glob(os.path.join(out, pattern)) if s0 < int(os.path.basename(f).split(".")[1]) <= s1]
    if not fs:
        raise SystemExit("no %s in (%d, %d] in %s" % (pattern, s0, s1, out))
    return sorted(fs)


def surf_window(out, s0, s1):
    """Per-element mean over the window; elements' hit counts summed. A dump with the wrong number of
    surface elements (a truncated write: campaign v2 c123 had one with 307 of 512 rows and no header) is
    skipped with a warning; the element count is the most common one and the mean is over complete dumps."""
    fs = window_files(out, "surf.*.dump", s0, s1)
    arrs = []
    for f in fs:
        try:
            arrs.append(np.loadtxt(f, skiprows=9, ndmin=2))
        except ValueError:
            arrs.append(None)
    counts = [a.shape[0] for a in arrs if a is not None]
    nel = max(set(counts), key=counts.count) if counts else 0
    acc, n, bad = None, 0, []
    for f, a in zip(fs, arrs):
        if a is None or a.shape[0] != nel:
            bad.append(os.path.basename(f)); continue
        a = a[np.argsort(a[:, 0])][:, 1:]
        acc = a if acc is None else acc + a
        n += 1
    if bad:
        print("surf_window: skipped %d malformed dump(s): %s" % (len(bad), ", ".join(bad)), file=sys.stderr)
    if n == 0:
        raise SystemExit("no complete surf dumps in (%d, %d] in %s" % (s0, s1, out))
    return acc / n, n


def grid_window(out, s0, s1):
    """Cell centres and window-mean nrho and mass density (cells are fixed during stage 3)."""
    fs = window_files(out, "grid.*.dump", s0, s1)
    d = stage2.read_dump(fs[0])
    nrho = np.zeros(len(d["id"]))
    massrho = np.zeros(len(d["id"]))
    for f in fs:
        e = stage2.read_dump(f)
        o = np.argsort(e["id"])
        nrho += e["nrho"][o]
        massrho += e["massrho"][o]
    o = np.argsort(d["id"])
    return d["xc"][o], d["yc"][o], nrho / len(fs), massrho / len(fs), len(fs)


def dist_data(pmf, hdr):
    """The original `data` dict: bin-centre meshgrids and joint pmf (interior bins)."""
    c = H.centers(hdr)
    T, N, Z = np.meshgrid(c, c, c, indexing="ij")
    return {"Tdata": T, "Ndata": N, "Zdata": Z, "joint_pmf": pmf}


def station_moments(data, n_i, m, shear="incident", energy="full", T_wall=None, pmf_number=None, n_number=None):
    """Fluxes of the (mass-weighted, for a mixture) pmf with n_i = rho / m: mass-based p_n, p_t, e.
    Gin is the number flux from the number-weighted pmf when given (mixtures), else n_i <-v_n>_in."""
    pn = momentum_flux_from_3d_distribution(1, 1, data, n_i, m_spec=m)
    if shear == "incident":
        pt = momentum_flux_from_3d_distribution(0, 1, data, n_i, m_spec=m)
    else:                                          # full tensor, both halves (conserved through a thin layer)
        pmf, T, N = data["joint_pmf"], data["Tdata"], data["Ndata"]
        pt = m * n_i * float((pmf * T * N).sum())
    pmf, N = data["joint_pmf"], data["Ndata"]
    gin = (n_number * float((pmf_number * np.where(N < 0, -N, 0.0)).sum())) if pmf_number is not None else \
        n_i * float((pmf * np.where(N < 0, -N, 0.0)).sum())
    if energy == "full":                           # both halves (original)
        e = -heat_flux_from_3D_distribution(data, n_i, m_spec=m)[1]
    else:                                          # incoming half + full-accommodation closure:
        T, Z = data["Tdata"], data["Zdata"]        # re-emitted molecules carry 2 k T_wall each
        ke = 0.5 * m * (T * T + N * N + Z * Z)
        e = n_i * float((pmf * ke * np.where(N < 0, -N, 0.0)).sum()) - 2 * K_B * T_wall * gin
    return {"Gin": gin, "pn": pn, "pt": pt, "e": e}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case_dir")
    ap.add_argument("--set", default="stage3_00")
    ap.add_argument("--mass", type=float, default=None,
                    help="reference molecular mass m (default: the case's gas mean mass; fluxes use rho = n m)")
    ap.add_argument("--plot", default=None)
    ap.add_argument("--energy", choices=["full", "incident"], default="full",
                    help="full: both halves (original); incident: E_in - 2 k T_wall Gamma_in (diffuse wall)")
    ap.add_argument("--density", choices=["cells", "weight"], default="weight",
                    help="weight (default since 2026-10-30): sum(weight) / area, the density the targets use; "
                         "cells: mean grid nrho of the station's cells (original) -- biased once stations are "
                         "thinner than a cell (nearest-cell fallback; v08 station 17: Cp -4.9 %% vs -0.3 %%)")
    ap.add_argument("--shear", choices=["incident", "full"], default="incident",
                    help="incident: v_n < 0 half (original); full: both halves")
    a = ap.parse_args()
    D = os.path.abspath(a.case_dir)
    out = os.path.join(D, "out", a.set)
    meta = json.load(open(os.path.join(out, "stations.json")))
    cg = json.load(open(os.path.join(D, "case_gas.json")))
    row = json.load(open(os.path.join(D, "case.json")))["row"]
    gs = GAS.get(cg.get("gas", "argon"))
    if a.mass is None:
        a.mass = gs.m_mean
    s0, s1 = meta["sample_steps"]
    mix = MX.Stations(out, meta, D)
    hdr = mix.hdr
    edges = mix.edge_fractions()
    multi = len(mix.species) > 1
    S, nsurf = surf_window(out, s0, s1)
    col = {k: i for i, k in enumerate(SURF)}
    xc, yc, nrho, massrho, ngrid = grid_window(out, s0, s1)
    X = np.column_stack((xc, yc))
    P = stage2.read_surf(os.path.join(D, cg["surf"]))
    geo = {g["index"]: g for g in S_.read_station_file(os.path.join(D, meta["station_file"]))}

    rho, U, n_inf = row["rho_inf"], row["U_inf"], row["n_inf"]
    q_inf, e_inf = 0.5 * rho * U ** 2, 0.5 * rho * U ** 3
    p_inf = n_inf * K_B * row["T_inf_K"]
    rows = []
    for sm in meta["stations"]:
        k = sm["station"]
        g = geo[k]
        seg = S_.station_segments(sm, len(P))             # wrap-aware (L8)
        inside = S_._inside_station(g, X) & (nrho > 0)
        if not inside.any():                       # station thinner than its cells: nearest cells
            mid = np.mean([0.5 * (P[i] + P[(i + 1) % len(P)]) for i in seg], 0)
            dd = np.hypot(xc - mid[0], yc - mid[1])
            inside = np.zeros(len(xc), bool)
            inside[np.argsort(np.where(nrho > 0, dd, np.inf))[:4]] = True
        n_c = float(nrho[inside].mean())
        rho_c = float(massrho[inside].mean())
        d = mix.station(k, S_.gas_area(g, P), number_pmf=multi)
        n_w = d["n"]
        rho_i = rho_c if a.density == "cells" else d["rho"]
        edge = max(e[k] for e in edges.values())
        mo = station_moments(dist_data(d["pmf"], hdr), rho_i / a.mass, a.mass, a.shear, a.energy,
                             float(row["T_wall_K"]), d.get("pmf_number"),
                             (n_c if a.density == "cells" else n_w) if multi else None)
        hit = seg[S[seg, col["n"]] > 0]
        nh, th = np.array(sm["normal"]), np.array(sm["tangent"])
        if len(hit):
            tr = np.array([(S[hit, col["px"]] + S[hit, col["shx"]]).mean(),
                           (S[hit, col["py"]] + S[hit, col["shy"]]).mean()])
            ds = {"Gin": float(S[hit, col["nflux_incident"]].mean()), "pn": -float(tr @ nh),
                  "pt": -float(tr @ th), "e": float(S[hit, col["ke"]].mean())}
        else:
            ds = {key: np.nan for key in mo}
        rows.append({"station": k, "ang": S_.station_angle_deg(P, seg), "windward": S_.windward(sm),
                     "corner": bool(sm.get("corner", False)), "cells": int(inside.sum()), "n_i": n_c, "n_w": n_w, "edge": edge,
                     "raw": int(sum(d["raw_species"].values())),
                     "dist": {"Gin": mo["Gin"] / (n_inf * U), "Cp": (mo["pn"] - p_inf) / q_inf,
                              "Cf": mo["pt"] / q_inf, "Ch": mo["e"] / e_inf},
                     "dsmc": {"Gin": ds["Gin"] / (n_inf * U), "Cp": (ds["pn"] - p_inf) / q_inf,
                              "Cf": ds["pt"] / q_inf, "Ch": ds["e"] / e_inf}})

    d_ = np.array(meta["delta_m"])
    print("%s %s: %d stations, delta %.3g-%.3g mm, %d samples; surf %d dumps, grid %d dumps (steps %d-%d); m %.4g kg;"
          " density %s, shear %s, energy %s" % (row["case"], a.set, len(rows), 1e3 * d_.min(), 1e3 * d_.max(),
                                    hdr["nsamples"], nsurf, ngrid, s0, s1, a.mass, a.density, a.shear, a.energy))
    r_n = np.array([r["n_w"] / r["n_i"] for r in rows])
    print("  density: sum(weight)/area over mean cell nrho  min %.3f median %.3f max %.3f;  cells per station min %d;"
          "  max weight outside +-%g m/s %.1e" % (r_n.min(), np.median(r_n), r_n.max(),
                                                    min(r["cells"] for r in rows), hdr["hi"], max(r["edge"] for r in rows)))
    # any shape (L11): Phi about the centroid (0 facing upstream), windward = wall faces the flow;
    # corner stations (sharp vertices; bisector frame, two faces' surface elements) are reported apart
    ang = np.array([r["ang"] for r in rows])
    o = np.argsort(ang)
    ang = ang[o]
    keys = ["Gin", "Cp", "Cf", "Ch"]
    C = {q: (np.array([rows[i]["dsmc"][q] for i in o]), np.array([rows[i]["dist"][q] for i in o])) for q in keys}
    corner = np.array([rows[i]["corner"] for i in o])
    smooth = ~corner
    wind = np.array([rows[i]["windward"] for i in o]) & smooth
    stat = lambda e, m: ((np.nanmax(np.abs(e[m])), np.sqrt(np.nanmean(e[m] ** 2))) if m.any() else (np.nan, np.nan))
    print("  error as %% of peak |DSMC|:     non-corner stations (%d)      windward non-corner (%d)%s"
          % (smooth.sum(), wind.sum(), "        corners (%d)" % corner.sum() if corner.any() else ""))
    for q in keys:
        ds, di = C[q]
        pk = np.nanmax(np.abs(ds))
        e = 100 * (di - ds) / pk
        line = "  %-3s (peak %7.4f)   max %5.2f %%  rms %5.2f %%     max %5.2f %%  rms %5.2f %%" % (
            (q, pk) + stat(e, smooth) + stat(e, wind))
        if corner.any():
            line += "     max %5.2f %%" % stat(e, corner)[0]
        print(line)

    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        SURFC, HISTC = "#2a78d6", "#eb6834"                  # categorical slots 1, 2 (validated)
        INK, INK2, GRID, BG = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
        plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
                             "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID})
        titles = {"Gin": "incident flux  $\\Gamma_{in} / (n_\\infty U_\\infty)$",
                  "Cp": "$C_p = (p - p_\\infty) / q_\\infty$", "Cf": "$C_f = \\tau / q_\\infty$",
                  "Ch": "$C_h = q_w / (\\frac{1}{2} \\rho_\\infty U_\\infty^3)$"}
        fig, ax = plt.subplots(2, 4, figsize=(15, 6.2), sharex=True, facecolor=BG,
                               gridspec_kw={"height_ratios": [3, 1.3]}, constrained_layout=True)
        for j, q in enumerate(keys):
            ds, di = C[q]
            pk = np.nanmax(np.abs(ds))
            a0, a1 = ax[0, j], ax[1, j]
            for a_ in (a0, a1):
                a_.set_facecolor(BG)
                a_.grid(True, color=GRID, lw=0.8)
                a_.set_axisbelow(True)
                for sp in ("top", "right"):
                    a_.spines[sp].set_visible(False)
            a0.plot(ang, ds, "-", color=SURFC, lw=2, label="DSMC surface")
            a0.plot(ang, di, "o", color=HISTC, ms=6, mec=BG, mew=1.2, label="station distribution")
            a0.set_title(titles[q], fontsize=11)
            a1.axhline(0, color=INK2, lw=0.8)
            a1.plot(ang, 100 * (di - ds) / pk, "o-", color=HISTC, lw=1.2, ms=5, mec=BG, mew=1.0)
            a1.set_xlabel("$\\Phi$ about centroid, 0 = upstream [deg]")
            a1.set_xticks([-180, -90, 0, 90, 180])
            if j == 0:
                a1.set_ylabel("distribution - DSMC\n[% of peak]")
        ax[0, 0].legend(frameon=False, loc="upper left")
        fig.suptitle("%s (Kn %g), %s: station distributions vs DSMC surface   [delta %.3g-%.3g mm, %d samples;"
                     " density %s, shear %s, energy %s]" % (row["case"], row["kn"], a.set, 1e3 * d_.min(),
                                                 1e3 * d_.max(), hdr["nsamples"], a.density, a.shear, a.energy), color=INK)
        fig.savefig(a.plot, dpi=130, facecolor=BG)
        print("  wrote", a.plot)


if __name__ == "__main__":
    main()
