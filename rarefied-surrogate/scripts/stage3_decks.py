#!/usr/bin/env python3
"""Write stage-3 decks (one per station set) for a case that has finished stage 2.

Stations come from the case's latest stage-2 grid dump: delta = min(c * lambda_wall,
cap * L); the particle budget and sampling length from rarefied.sparta.stage3.
The decorrelation run is 5 median near-wall collision times (at most 2 L / U_inf),
rounded up to the 1000-step averaging period; sampling starts right after it
(fix ave/histo_stations ... start <step>, outputs counted from that step).

    python3 scripts/stage3_decks.py <case_dir> --manifest <manifest.csv> [--repeats 2]
    python3 scripts/stage3_decks.py <case_dir> --row-json case.json --repeats 1 --refill

Particle budget: if it asks for a ppc factor f > 1 and the case has no refill
yet, --refill writes in.stage2b (stage2.write_refill: fnum / f, >= 2 domain
flow-throughs) and stops; run it, then rerun this script for the stage-3 decks
(they then start from the stage-2b restart and its step count).
"""
import argparse, csv, glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from rarefied.sparta import stage2, stations as S, stage3   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case_dir")
    g0 = ap.add_mutually_exclusive_group(required=True)
    g0.add_argument("--manifest")
    g0.add_argument("--row-json", help="case.json with the case row under 'row' (argon cylinder cases)")
    ap.add_argument("--refill", action="store_true", help="write in.stage2b if the budget needs f > 1")
    ap.add_argument("--f-max", type=int, default=8, help="largest ppc factor the budget may ask for "
                    "(1 = never refill; sample longer instead)")
    ap.add_argument("--max-sample", type=int, default=None,
                    help="cap on sampling steps (near-vacuum wake stations then get fewer raw samples)")
    ap.add_argument("--n-sample", type=int, default=None,
                    help="fixed sampling steps for every case (overrides the budget and --max-sample; campaign "
                         "recipe 300000, user 2026-11-03, L27)")
    ap.add_argument("--kappa-max-sample", type=int, default=None,
                    help="cap for the sampling the curvature-limited stations ask for (their own budget); the case "
                         "samples max(min(--max-sample, budget), min(this, curvature-limited budget)). Campaign "
                         "2000000: Cp on rounded noses passes at 2M, not at 300k (v05 5.6 -> 2.9 %%, v06 4.9 -> 2.5 %%, L28)")
    ap.add_argument("--n-blocks", type=int, default=1,
                    help="batch-means blocks of the sampling window (one histogram output each; they sum to the "
                         "single-window histogram), for per-station target noise variances (L28)")
    ap.add_argument("--floor-cells", type=float, default=0.0,
                    help="delta >= this many finest stage-2 cells (the stage-3 dt then shrinks so 3 c_bar(T_wall) dt <= min delta)")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--kappa-c", type=float, default=0.0,
                    help="curvature limit: delta <= kappa_c / |kappa_wall| (0 = off). Station Cp error is set by "
                         "delta*kappa: <= 0.7 %% below 0.1, up to 8 %% for 0.3-1, 5-33 %% above 1 (validation set, L24)")
    ap.add_argument("--c", type=float, default=1.0)
    ap.add_argument("--cap-L", type=float, default=0.05)
    ap.add_argument("--ppc", type=float, default=25)
    ap.add_argument("--nevery", type=int, default=10)
    ap.add_argument("--reps", default=None, help="comma list of repeat indices to write (default all)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--weight", default="cell", choices=["cell", "none"])
    ap.add_argument("--legacy-compare", action="store_true",
                    help="also run the old per-station ave/histo_nd fixes (cross-check only)")
    a = ap.parse_args()
    D = os.path.abspath(a.case_dir); c = os.path.basename(D)
    if a.manifest:
        r = next(x for x in csv.DictReader(open(a.manifest)) if x["case"] == c)
    else:
        r = json.load(open(os.path.join(D, a.row_json)))["row"]
        cg = os.path.join(D, "case_gas.json")
        if os.path.exists(cg):                      # the grid's actual inner cell
            r = dict(r, cell_inner_m=json.load(open(cg))["h_inner_m"])
    sz = json.load(open(os.path.join(D, "stage2_sizing.json")))
    refilled = os.path.exists(os.path.join(D, "in.stage2b"))
    pf = json.load(open(os.path.join(D, "stage2_ppc.json")))["ppc_factor"] if refilled else 1
    # the restart stage 3 reads, and the step it ends on (= its last dump)
    sdir = os.path.join(D, "out", "stage2b" if refilled else "stage2")
    dump = sorted(glob.glob(os.path.join(sdir, "grid.*.dump")))[-1]
    start = int(os.path.basename(dump).split(".")[1])
    if refilled and not os.path.exists(os.path.join(sdir, "stage2b.restart")):
        raise SystemExit("%s: in.stage2b exists but has not run (no out/stage2b/stage2b.restart)" % c)
    if refilled:
        pf_dump = pf          # the stage-2b dump already holds the refilled particle counts
        pf = 1
    P = stage2.read_surf(os.path.join(D, c + ".surf")); d = stage2.read_dump(dump)
    L = np.ptp(P, axis=0).max(); h_in = float(r["cell_inner_m"]); dt = sz["dt2_s"]
    lam = S.wall_lambda(P, d, 2 * h_in)
    # floor: a few finest cells, and the distance a wall-temperature molecule moves in 3 steps
    from importlib import import_module
    gname = json.load(open(os.path.join(D, "case_gas.json"))).get("gas", "air") \
        if os.path.exists(os.path.join(D, "case_gas.json")) else "air"
    mgas = import_module("rarefied.flow.argon").M if gname == "argon" else import_module("rarefied.flow.air").M_AIR
    cbar_w = np.sqrt(8 * 1.380649e-23 * float(r["T_wall_K"]) / (np.pi * mgas))
    # thickness from lambda (and an optional cell floor); the time step, not the station, yields to the
    # "3 wall-molecule steps across the thinnest station" rule (readiness L20, 2026-10-30): before, the
    # floor 3 c_bar_w dt2 thickened every station on hot walls / unrefined grids (v08: 14.5 mm vs ~5 mm)
    floor = a.floor_cells * sz["h_finest_m"]
    delta = np.maximum(np.minimum(a.c * lam, a.cap_L * L), floor)
    delta_lam = delta.copy()                       # the lambda rule alone (before the curvature limit)
    if a.kappa_c > 0:
        kap = S.wall_curvature(P)
        delta = np.where(kap > 0, np.minimum(delta, a.kappa_c / np.maximum(kap, 1e-300)), delta)
    dt2 = dt
    dt = min(dt2, float(delta.min()) / (3 * cbar_w))
    tau = S.wall_lambda(P, {**d, "lam": d["tau"]}, 2 * h_in)
    reps = [int(x) for x in a.reps.split(",")] if a.reps else range(a.repeats)
    for rep in reps:
        off = rep / a.repeats
        st = S.build(P, delta, offset=off); fr = stage3.station_frames(P, st); v = S.validate(P, delta, st)
        for s in st:   # thinned by the curvature limit (L24/L27): sampled at the fixed step count, gated on Cp only
            s["kappa_limited"] = bool(np.any(delta[s["segs"]] < delta_lam[s["segs"]] * (1 - 1e-9)))
        cnt = stage3.expected_counts(P, st, d, a.ppc * (pf_dump if refilled else 1), float(r["n_inf"]))
        # after a refill the counts are measured, and no further refill will run. The refill / sampling budget
        # follows the lambda-rule stations only: curvature-limited stations are thin by construction (2-8
        # particles at the nose) and would otherwise force an 8x refill (fixed step count, user 2026-11-03, L27)
        kl = {s["index"] for s in st if s["kappa_limited"]}
        b = stage3.budget([x for x in cnt if x["station"] not in kl] or cnt, f_max=1 if refilled else a.f_max)
        if kl:
            # ... but the sampling length follows every station at that ppc factor, capped by --max-sample:
            # min(budget, 300k) as before the limit (a case without curvature-limited stations keeps its own,
            # often much shorter, budget; v04 6k steps, not 300k)
            ball = stage3.budget([{**x, "particles": x["particles"] * b["ppc_factor"]} for x in cnt], f_max=1)
            b = {**b, "n_sample": ball["n_sample"], "n_sample_lambda_stations": b["n_sample"],
                 "emptiest_station_particles_all": ball["emptiest_station_particles_stage2"]}
            bk = stage3.budget([{**x, "particles": x["particles"] * b["ppc_factor"]} for x in cnt
                                if x["station"] in kl], f_max=1)
            b["n_sample_kappa_stations"] = bk["n_sample"]
        if not refilled and b["ppc_factor"] > 1:
            if not a.refill:
                raise SystemExit("%s: budget needs ppc factor %d; rerun with --refill" % (c, b["ppc_factor"]))
            fnum1 = float(json.load(open(os.path.join(D, "case_gas.json")))["fnum"])
            path = stage2.write_refill(D, r, sz, b["ppc_factor"], fnum1)
            print("%s: emptiest station %.0f particles -> ppc factor %d; wrote %s (run it, then rerun this)"
                  % (c, b["emptiest_station_particles_stage2"], b["ppc_factor"], path))
            return
        n_sample = b["n_sample"]
        if a.n_sample:
            n_sample = int(np.ceil(a.n_sample / 1000) * 1000)
            b = {**b, "n_sample_budget": b["n_sample"], "n_sample": n_sample, "n_sample_fixed": True}
        elif a.max_sample and n_sample > a.max_sample:
            n_sample = int(np.ceil(a.max_sample / 1000) * 1000)
            b = {**b, "n_sample_budget": b["n_sample"], "n_sample": n_sample, "n_sample_capped": True}
        if not a.n_sample and a.kappa_max_sample and "n_sample_kappa_stations" in b:
            nk = min(int(np.ceil(a.kappa_max_sample / 1000) * 1000), b["n_sample_kappa_stations"])
            if nk > n_sample:          # starved curvature-limited stations extend the run (Cp, L28)
                n_sample = nk
                b = {**b, "n_sample": n_sample, "n_sample_kappa_extended": True}
        if n_sample % (a.nevery * a.n_blocks):
            n_sample = int(np.ceil(n_sample / (a.nevery * a.n_blocks)) * a.nevery * a.n_blocks)
            b = {**b, "n_sample": n_sample}
        # decorrelation: 5 near-wall collision times (median along the wall; the
        # max is the near-vacuum wake at high Kn), capped at 2 body transits L / U_inf
        t_dec = min(5 * float(np.median(tau)), 2 * L / float(r["U_inf"]))
        # sampling starts right after it (fix ... start s0), on the averaging period
        s0 = int(np.ceil((start + np.ceil(t_dec / dt)) / 1000) * 1000)
        meta = {"c_lambda": a.c, "cap_L": a.cap_L, "delta_floor_m": floor, "dt_s": dt, "dt2_s": dt2,
                "kappa_c": a.kappa_c, "n_kappa_limited": len(kl),
                "dt_rule": "min(dt2, min(delta) / (3 c_bar(T_wall)))", "steps_per_crossing_min": float(
                    delta.min() / (cbar_w * dt)),
                "ppc_factor": pf_dump if refilled else 1, "n_decor": s0 - start,
                "n_sample": n_sample, "sample_steps": [s0, s0 + n_sample], "expected_particles": cnt,
                "budget": b, "validation": v, "lambda_wall_m": lam.tolist(), "delta_m": delta.tolist(),
                "delta_lambda_m": delta_lam.tolist(),
                "source_dump": os.path.basename(dump)}
        path = stage3.write_stage3(D, r, st, fr, rep, off, s0 - start, n_sample, dt, meta,
                                   nevery=a.nevery, tag=a.tag, weight=a.weight,
                                   legacy_compare=a.legacy_compare, start=start, nblocks=a.n_blocks)
        print("%s: %d stations (%d corner, %d curvature-limited), decor %d, sample %d (steps %d-%d), "
              "expected particles min %.3g (%.3g excluding curvature-limited)"
              % (os.path.basename(path), len(st), sum(s["corner"] for s in st), len(kl), s0 - start, n_sample, s0,
                 s0 + n_sample, min(x["particles"] for x in cnt), b["emptiest_station_particles_stage2"]))


if __name__ == "__main__":
    main()
