#!/usr/bin/env python3
"""Pass / fail gates for one case after its chain, and the campaign ledger (readiness L12).

    python3 scripts/case_gates.py <sparta_case> <aerof_case> [--set stage3_00_thin] [--ledger ROOT/ledger.json]

Gates (GATES below; `gate` = blocks the case, `report` = recorded only):
  DSMC   drag drift over the stage-3 sampling window (second vs first half); histogram edge weight;
         station validation (max wall distance / delta, near-wall coverage, overlap); [report] pitot ratio,
         Kn_cell >= 2 fraction near the wall, sampled particles in the emptiest station
  AERO-F step-2 residual at the Eps 1e-8 stop (L26) (M14/M17), drag steady over the last 100 iterations, postpro
         fields + .exo present
  targets (scripts/rot_check.compute, Hermite B with the CFD density vs the SPARTA surface, windward
         non-corner max, % of each peak): Cp; Cf, q_rot and q_total over the lambda-rule stations only
         (curvature-limited stations reported apart, L27). Noise-aware and NaN-safe (L29): a gate value is
         the largest error whose station exceeds 3 sigma of its batch-means noise (raw maxima reported);
         stations without wall impacts are excluded and counted; q_rot is % of max(peak |Ch_rot|, peak |Ch_total|); rotational q_rot (deployed, from theta_r) vs surface erot
         and total q_w vs etot as % of peak |Ch_total|
Writes <aerof_case>/gates.json and updates the ledger entry {case: {"gates": ..., "status": pass|fail, ...}}.
Exit 0 if every `gate` passes, 1 otherwise.
"""

import argparse
import fcntl
import glob
import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)

GATES = {   # name: (kind, limit, comparison)  -- tentative limits, from the argon and v08 results
    "dsmc_cd_drift_pct": ("gate", 2.0, "<="),
    "dsmc_edge_weight": ("gate", 1e-3, "<="),
    "dsmc_station_max_dist_over_delta": ("gate", 1.02, "<="),   # sag overreach up to 2 % of delta
    "dsmc_station_min_coverage": ("gate", 0.97, ">="),
    "dsmc_station_max_overlap": ("gate", 0.01, "<="),
    "dsmc_pitot_ratio": ("report", None, None),
    "dsmc_kn_cell_ge2_frac": ("report", None, None),
    "dsmc_min_sampled_particles": ("report", None, None),
    "aerof_step2_residual": ("gate", 1.05e-8, "<="),             # Eps 1e-8 (L26, 2026-11-03)
    "aerof_drag_variation_100": ("gate", 1e-4, "<="),
    "aerof_postpro_complete": ("gate", 1, ">="),
    "targets_Cp_pct": ("gate", 3.0, "<="),
    "targets_Cf_pct": ("gate", 5.0, "<="),
    "targets_q_rot_pct": ("gate", 3.0, "<="),
    "targets_q_total_pct": ("gate", 5.0, "<="),
    "targets_kappa_limited_n": ("report", None, None),
    "targets_kappa_limited_Cf_pct": ("report", None, None),
    "targets_kappa_limited_q_total_pct": ("report", None, None),
    "targets_no_wall_hit_stations": ("report", None, None),
}


def dsmc_checks(D, set_):
    out = {}
    from rarefied.sparta import stage2
    row = json.load(open(os.path.join(D, "case.json")))["row"]
    cg = json.load(open(os.path.join(D, "case_gas.json")))
    sub = "stage2b" if os.path.exists(os.path.join(D, "out", "stage2b", "forces.dat")) else "stage2"
    # steadiness over the stage-3 SAMPLING window (stage 2/2b can be only 1-2 force windows long):
    # mean drag of the second half vs the first half
    f = np.loadtxt(os.path.join(D, "out", set_, "forces.dat"), skiprows=1, ndmin=2)
    cd = f[:, 2]
    h = len(cd) // 2
    out["dsmc_cd_drift_pct"] = float(abs(100 * (cd[h:].mean() / cd[:h].mean() - 1))) if h >= 2 else float("nan")
    meta = json.load(open(os.path.join(D, "out", set_, "stations.json")))
    v = meta["validation"]
    out["dsmc_station_max_dist_over_delta"] = max(x["max_dist_over_delta"] for x in v)
    out["dsmc_station_min_coverage"] = min(x["band_coverage"] for x in v)
    out["dsmc_station_max_overlap"] = max(x["frac_overlap_other_stations"] for x in v)
    from rarefied.moments import mixture as MX
    mix = MX.Stations(os.path.join(D, "out", set_), meta, D)
    out["dsmc_edge_weight"] = max(max(e.values()) for e in mix.edge_fractions().values())
    ns = mix.hdr["nsamples"]
    out["dsmc_min_sampled_particles"] = float(min(sum(mix.files[sp][1][mix.index[k]]["total_raw"] for sp, _, _ in mix.species)
                                                  / ns for k in mix.ids))
    # pitot (face-on segments) and Kn_cell near the wall from the last stage-2 dumps
    from rarefied.sparta import stations as S_
    from rarefied.flow import air
    P = stage2.read_surf(os.path.join(D, cg["surf"]))
    sd = sorted(glob.glob(os.path.join(D, "out", sub, "surf.*.dump")))
    i = S_.stagnation_segments(P)
    if sd and len(i):
        s = np.loadtxt(sd[-1], skiprows=9); s = s[np.argsort(s[:, 0])]
        pit = air.pitot_pressure_ratio(row["mach"]) / (air.GAMMA * row["mach"] ** 2)
        out["dsmc_pitot_ratio"] = float(s[i, 7].mean() / (row["rho_inf"] * row["U_inf"] ** 2) / pit)
    gd = sorted(glob.glob(os.path.join(D, "out", sub, "grid.*.dump")))
    if gd:
        G = stage2.read_dump(gd[-1])
        ok = (G["nrho"] > 0) & (G["lam"] < 1e19) & (G["knall"] > 0)
        dist = stage2.wall_distance(G["xc"][ok], G["yc"][ok], P)
        sz = json.load(open(os.path.join(D, "stage2_sizing.json")))
        m = dist <= sz["lam_ref_m"]
        out["dsmc_kn_cell_ge2_frac"] = float((G["knall"][ok][m] >= 2).mean()) if m.any() else float("nan")
    return out


def aerof_checks(R):
    out = {}
    case = json.load(open(os.path.join(R, "case.json")))
    S = os.path.join(R, "simulations", case["name"])
    # the latest step-2 log (log_step2_to1e8.out: a 1e-7 -> 1e-8 continuation of an older case)
    logs = sorted(glob.glob(os.path.join(S, "log_step2*.out")), key=os.path.getmtime)
    its = [l for l in open(logs[-1]) if l.startswith("It ")] if logs else []
    out["aerof_step2_residual"] = float(re.search(r"Res = ([0-9.eE+-]+)", its[-1]).group(1)) if its else float("nan")
    v = {}
    for l in open(os.path.join(S, "results", "LiftandDrag.out")):
        if l.startswith("#") or not l.strip():
            continue
        w = l.split()
        v[int(w[0])] = float(w[4])
    last = max(v)
    win = [v[i] for i in range(last - 100, last + 1) if i in v]
    out["aerof_drag_variation_100"] = float((max(win) - min(win)) / abs(v[last]))
    pp = os.path.join(S, "postpro")
    have = all(os.path.exists(os.path.join(pp, f + ".xpost")) for f in ("Density", "Pressure", "Temperature", "Velocity"))
    out["aerof_postpro_complete"] = int(have and os.path.exists(os.path.join(S, case["name"] + ".exo")))
    return out


def target_checks(D, R, set_, key):
    import rot_check
    rows, summ, _, _ = rot_check.compute(D, R, set_, key)
    # noise-aware, NaN-safe gate values (readiness L29): the largest error among stations whose error exceeds
    # 3 sigma of the batch-means noise (unknown sigma counts as significant); the raw maxima are reported.
    # Cp over every non-corner windward station; Cf / q_rot / q_total over the lambda-rule stations (L27);
    # q_rot as % of max(peak |Ch_rot|, peak |Ch_total|) (hot walls: rotation opposing translation makes Ch_total small)
    G, mk = summ["gates"], summ["max_err_pct_kappa_limited"]
    out = {"targets_Cp_pct": G["Cp"]["significant_max"], "targets_Cf_pct": G["Cf"]["significant_max"],
           "targets_q_rot_pct": G["q_rot"]["significant_max"], "targets_q_total_pct": G["q_total"]["significant_max"],
           "targets_kappa_limited_n": mk["n"], "targets_kappa_limited_Cf_pct": mk["Cf"],
           "targets_kappa_limited_q_total_pct": mk["q_w_dep_vs_etot"],
           "targets_no_wall_hit_stations": summ["n_no_wall_hits"],
           "theta_r_windward": summ["theta_r_range_windward"], "rot_over_trans": summ["windward_integrated"]["rot_over_trans_dsmc"]}
    for q in ("Cp", "Cf", "q_rot", "q_total"):
        out["targets_%s_pct_raw" % q] = G[q]["raw_max"]
        out["targets_%s_worst_z" % q] = G[q]["worst_z"]
    return out


def judge(vals):
    res, ok = {}, True
    for k, val in vals.items():
        kind, lim, cmp = GATES.get(k, ("report", None, None))
        passed = None
        if kind == "gate":
            passed = bool(np.isfinite(val) and (val <= lim if cmp == "<=" else val >= lim))
            ok &= passed
        res[k] = {"value": val, "kind": kind, "limit": lim, "pass": passed}
    return res, ok


def update_ledger(path, case, entry):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path + ".lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        led = json.load(open(path)) if os.path.exists(path) else {}
        led.setdefault(case, {}).update(entry)
        tmp = path + ".tmp"
        json.dump(led, open(tmp, "w"), indent=1, default=float)
        os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("sparta_case")
    ap.add_argument("aerof_case")
    ap.add_argument("--set", default="stage3_00_thin")
    ap.add_argument("--key", default="v1_K4")
    ap.add_argument("--ledger", default=None)
    a = ap.parse_args()
    D, R = os.path.abspath(a.sparta_case), os.path.abspath(a.aerof_case)
    vals, errors = {}, {}
    for name, fn in (("dsmc", lambda: dsmc_checks(D, a.set)), ("aerof", lambda: aerof_checks(R)),
                     ("targets", lambda: target_checks(D, R, a.set, a.key))):
        try:
            vals.update(fn())
        except Exception as e:                         # noqa: BLE001 -- a missing stage fails its gates
            errors[name] = "%s: %s" % (type(e).__name__, e)
    extra = {k: vals.pop(k) for k in ("theta_r_windward", "rot_over_trans") if k in vals}
    res, ok = judge(vals)
    for k, (kind, _, _) in GATES.items():
        if kind == "gate" and k not in res:
            res[k] = {"value": None, "kind": kind, "limit": GATES[k][1], "pass": False}
            ok = False
    entry = {"status": "pass" if ok else "fail", "gates": res, "info": extra, "errors": errors,
             "checked": time.strftime("%Y-%m-%dT%H:%M:%S"), "set": a.set}
    json.dump(entry, open(os.path.join(R, "gates.json"), "w"), indent=1, default=float)
    if a.ledger:
        update_ledger(a.ledger, os.path.basename(D), entry)
    print("%s: %s" % (os.path.basename(D), entry["status"].upper()))
    for k, r in res.items():
        print("  %-36s %-6s %-12s %s" % (k, r["kind"], ("%.4g" % r["value"]) if isinstance(r["value"], (int, float)) and
                                       r["value"] is not None else r["value"],
                                       "" if r["pass"] is None else ("ok" if r["pass"] else "FAIL (limit %s)" % r["limit"])))
    for k, e in errors.items():
        print("  error in %s checks: %s" % (k, e))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
