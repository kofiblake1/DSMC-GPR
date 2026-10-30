"""Campaign design: sample (Mach, altitude, Kn, T_wall), pair each point with a shape,
and estimate the DSMC grid, time step and run length for it.

One row per case. Both solvers are later built from the same row, so it is the
single source of truth for a case's freestream and size.

Sizing (all rules are factors in RULES and can be tweaked):
  * freestream (rho, T) from the 1976 standard atmosphere; gas = N2/O2 air
    (rarefied.flow.air); lambda_inf with SPARTA's own definition (rarefied.flow.gas: Bird eq. 4.77,
    the VSS air pairs; since 2026-10-30, was the Bird effective-VHS estimate, ~5-8 % lower), the
    mean collision time lambda / c_bar, Re_L with the VSS/Wilke viscosity the CFD fit uses;
  * characteristic length L = lambda_inf / Kn, applied to the shape's LARGEST
    BODY-AXIS EXTENT (the my_shapes `size_m` convention), so the dataset's own
    size is replaced and the shape is rescaled to L;
  * domain = the shape's flow-axis bounding box plus margins
    max(factor * L, min(n_mfp * lambda_inf, 5 L)) upstream / downstream / laterally;
  * stage-1 grid: cells min(lambda_inf, L/4) outside an inner box (the shape's
    extents x 1.2), and min(0.5 lambda_inf, L/50) inside it -- a base grid
    refined by nested 2x2 levels toward the box (deck_air);
  * dt = min(0.5 x freestream mean collision time, 0.5 x inner cell / U_inf):
    at Mach 5-10 U_inf/c_bar = 0.74 M, so the collision-time limit alone would
    let a particle cross 4-7 inner cells per step; the transit limit governs;
  * stage-1 length = 3 domain lengths / U_inf;
  * per-cell particle weighting: every cell holds ~`ppc_stage1` freestream
    particles whatever its size (fnum = n_inf / ppc); stage 3 multiplies ppc by
    `ppc_factor_stage3`.

Particle counts are freestream-based (ppc x cells): compression adds to them, so
they are lower bounds (c179 stage 1: estimate 4.2M, actual 5.5M). Core-hours use
one throughput constant measured on a stage-1 smoke run; stage 2/3, with more
collisions per particle, can be slower.

AERO-F: the mesh's only absolute length, the first BL cell, scales as
dn = C L / sqrt(Re_L) (aerof.blmesh.first_cell_for, C fixed by run24); every
other mesh length is already a multiple of the size, which becomes L.

Diagnostic:
  * stage-2 near-wall mean free path: a continuum upper bound on compression
    (pitot pressure at the wall temperature). Rarefaction compresses less, so
    the implied refined cell count is an upper bound.
"""

import csv
import json
import os

import numpy as np
from scipy.stats import qmc

from rarefied.aerof import blmesh as _blmesh
from rarefied.flow import air
from rarefied.flow import gas as _gas
from rarefied.flow.atmosphere import ussa1976

MY_SHAPES = os.path.expanduser("~/DSMC-GPR/scripts/my_shapes")
DEFAULT_POOLS = (os.path.join(MY_SHAPES, "dataset", "manifest.csv"),
                 os.path.join(MY_SHAPES, "dataset_sharp", "manifest.csv"))

RANGES = {"mach": (5.0, 10.0), "altitude_km": (80.0, 120.0), "kn": (0.01, 5.0),
          "t_wall_K": (500.0, 2500.0)}
LOG_SAMPLED = ("kn",)

RULES = {
    "inner_box_factor": 1.2,     # inner box = shape extents x this
    "inner_cell_mfp": 0.5,       # inner cell size / lambda_inf (<= 50 %)
    "inner_cell_max_L": 0.02,    # ... and <= L/50: at high Kn the body is smaller than
                                 # lambda_inf, so the inner box needs a geometric cap
                                 # (reached by nested 2x2 levels in deck_air)
    "outer_cell_mfp": 1.0,       # outer cell size / lambda_inf ...
    "outer_cell_max_L": 0.25,    # ... and <= L/4 (at high Kn a lambda-sized cell dwarfs the body)
    "margin_upstream_L": 1.0, "margin_downstream_L": 2.0, "margin_lateral_L": 1.5,
    "margin_min_mfp": 10.0,      # every margin is at least this many lambda_inf ...
    "margin_max_L": 5.0,         # ... but that lambda floor is capped at this many L: at high Kn
                                 # the far field only loses collisions with body-reflected
                                 # molecules, ~ (L/lambda) ln(lambda/margin), which is small
    "dt_mct": 0.5,               # dt <= this x freestream mean collision time
    "flowthroughs_stage1": 3.0,  # stage-1 length in domain lengths / U_inf
    "ppc_stage1": 25,            # particles per inner cell, freestream
    "ppc_factor_stage3": 4,
    "dt_transit_cell": 0.5,      # dt <= this x inner cell / U_inf
    "aerof_bl_thickness_L": 0.05,  # prep_myshape_case --bl-thickness-factor
    "aerof_bl_growth": 1.05,       # prep_myshape_case --bl-growth
    # AERO-F node count ~ a + b (farfield / far-field cell)^2, fitted to the 2026-10-29 builder tests
    # (512 wall points: c042 195k, c047 180k, c031 820k nodes; +-30 %)
    "aerof_nodes_a": 1.67e5, "aerof_nodes_b": 25.5,
    # stage-3 sampling steps vs Kn: the argon cylinder thin-station budgets (7k / 45k / 150k / 300k steps at
    # Kn 0.0092 / 0.092 / 0.92 / 4.6 VHS; Kn >= 1 capped by --max-sample)
    "stage3_steps_kn": [0.0092, 0.092, 0.92, 4.6], "stage3_steps": [7000.0, 45000.0, 150000.0, 300000.0],
    "throughput": 2.2e6,         # particle-steps per core-second: measured, whole stage 1 of
                                 # c179 (N2/O2, 24 ranks, 5.5M particles, 2026-10-16)
}


def margins(L, lam, rules=RULES):
    """(upstream, downstream, lateral) margins: max(factor L, min(n_mfp lambda, cap L))."""
    r = rules
    m = min(r["margin_min_mfp"] * lam, r["margin_max_L"] * L)
    return (max(r["margin_upstream_L"] * L, m), max(r["margin_downstream_L"] * L, m),
            max(r["margin_lateral_L"] * L, m))


def cell_sizes(L, lam, rules=RULES):
    """(inner, outer) stage-1 cell sizes: min(0.5 lambda, L/50) and min(lambda, L/4)."""
    r = rules
    return (min(r["inner_cell_mfp"] * lam, r["inner_cell_max_L"] * L),
            min(r["outer_cell_mfp"] * lam, r["outer_cell_max_L"] * L))


def design(n, seed, ranges=RANGES):
    """Optimised Latin hypercube over the ranges; Kn is log-uniform."""
    keys = list(ranges)
    u = qmc.LatinHypercube(d=len(keys), seed=seed, optimization="random-cd").random(n)
    pts = []
    for row in u:
        p = {}
        for k, x in zip(keys, row):
            lo, hi = ranges[k]
            p[k] = float(np.exp(np.log(lo) + x * np.log(hi / lo))) if k in LOG_SAMPLED \
                else float(lo + x * (hi - lo))
        pts.append(p)
    return pts


def load_pool(paths=DEFAULT_POOLS):
    rows = []
    for p in paths:
        for r in csv.DictReader(open(p)):
            r["manifest"] = p
            rows.append(r)
    return rows


def assign_shapes(n, pool, seed):
    """n shapes, stratified by family: equal counts, the remainder to random
    families. Within a family the pool is used up in random order before any
    shape repeats, so reuse is as even as possible (a shape then reappears at
    different flow conditions). Shuffled at the end so the shape order is
    independent of the parameter design."""
    rng = np.random.default_rng(seed)
    fams = sorted({r["family"] for r in pool})
    counts = {f: n // len(fams) for f in fams}
    for f in rng.choice(fams, n - sum(counts.values()), replace=False):
        counts[f] += 1
    chosen = []
    for f in fams:
        rows = [r for r in pool if r["family"] == f]
        while counts[f] > 0:
            take = min(counts[f], len(rows))
            chosen += [rows[i] for i in rng.choice(len(rows), take, replace=False)]
            counts[f] -= take
    return [chosen[i] for i in rng.permutation(len(chosen))]


def estimate(p, shape, rules=RULES):
    """Freestream, size and DSMC estimates for one (point, shape) pair."""
    r = rules
    T, p_ussa, rho, Mbar = ussa1976(p["altitude_km"])
    g = _gas.get("air")
    lam = float(g.mfp(rho, T))             # SPARTA's lambda definition (flow/gas.py; 2026-10-30)
    tau = lam / air.mean_speed(T)
    a = air.sound_speed(T)
    U = p["mach"] * a
    n_inf = rho / air.M_AIR
    L = lam / p["kn"]
    s = L / float(shape["size_m"])                     # rescale the dataset shape to L
    ex, ey = float(shape["extent_x_m"]) * s, float(shape["extent_y_m"]) * s
    area_body = float(shape["area_m2"]) * s ** 2

    up, dn, lat = margins(L, lam, r)
    Lx, Ly = ex + up + dn, ey + 2 * lat

    h_in, h_out = cell_sizes(L, lam, r)
    bx = min(r["inner_box_factor"] * ex, Lx)
    by = min(r["inner_box_factor"] * ey, Ly)
    A_dom, A_box = Lx * Ly, bx * by
    nx_in, ny_in = max(1, int(np.ceil(bx / h_in))), max(1, int(np.ceil(by / h_in)))
    cells_in = nx_in * ny_in
    cells_out = max(0, int(np.ceil((A_dom - A_box) / h_out ** 2)))
    cells1 = cells_in + cells_out

    Tw = p["t_wall_K"]
    dt_mct = r["dt_mct"] * tau
    dt_tr = r["dt_transit_cell"] * h_in / U
    dt = min(dt_mct, dt_tr)
    steps1 = int(np.ceil(r["flowthroughs_stage1"] * Lx / (U * dt)))
    # per-cell weighting (SPARTA `global weight cell volume`, as deck_air uses):
    # every cell holds ~ppc freestream particles whatever its size, and fnum is a
    # density per particle. Freestream-based, so compression adds to this.
    fnum = n_inf / r["ppc_stage1"]
    np1 = r["ppc_stage1"] * cells1
    np3 = np1 * r["ppc_factor_stage3"]
    ps1 = np1 * steps1
    core_h1 = ps1 / r["throughput"] / 3600.0

    # stage-2 upper bound: continuum pitot pressure at the wall temperature
    rho_w = air.pitot_pressure_ratio(p["mach"]) * rho * T / Tw
    lam_w = float(g.mfp(rho_w, Tw))
    cells2_ub = int(np.ceil(A_box / (r["inner_cell_mfp"] * lam_w) ** 2)) + cells_out
    np2_ub = r["ppc_stage1"] * max(cells2_ub, cells1) * max(lam / lam_w, 1.0)

    # AERO-F boundary-layer mesh at this size and Reynolds number
    Re = rho * U * L / float(g.mu(T))       # VSS/Wilke viscosity, as the CFD transport fit
    dn_aerof = _blmesh.first_cell_for(L, Re)
    nl_aerof = _blmesh.n_layers_for(r["aerof_bl_thickness_L"] * L, dn_aerof, r["aerof_bl_growth"])
    from rarefied.aerof import case_builder as _cb          # (late import: case_builder imports this module)
    kn_l = lam / L
    ff = _cb.farfield_factor(kn_l)
    smax = _cb.size_max_factor(kn_l, ff)
    nodes_af = r["aerof_nodes_a"] + r["aerof_nodes_b"] * (ff / smax) ** 2
    # DSMC stages 2 and 3, UPPER-BOUND estimates (computed below, after lam_w): per-cell weighting puts
    # ~ppc x n/n_inf particles in every refined cell, so particles ~ ppc x cells2_ub x (rho_w/rho_inf
    # ~ lam_inf/lam_w); stage 2 runs 2 domain flow-throughs at dt, stage 3 a sampling length
    # interpolated (log-log) on the argon cylinder budgets vs Kn (capped as there). Argon Kn 0.01
    # check: the stage-2 sizing estimate 184M particles vs 120M sampled.
    steps2 = max(2.0 * Lx / (U * dt), 2000)
    n3 = float(np.interp(np.log(kn_l), np.log(r["stage3_steps_kn"]), r["stage3_steps"]))

    return {
        "mach": p["mach"], "altitude_km": p["altitude_km"], "kn": p["kn"], "T_wall_K": Tw,
        "shape": shape["name"], "family": shape["family"],
        "shape_manifest": shape["manifest"], "rotation_deg": float(shape["rotation_deg"]),
        "T_inf_K": T, "rho_inf": rho, "p_ussa_Pa": p_ussa, "p_model_Pa": rho * air.R_AIR * T,
        "M_ussa": Mbar, "n_inf": n_inf, "a_inf": a, "U_inf": U,
        "mfp_inf_m": lam, "mct_inf_s": tau, "L_m": L, "Re_L": Re,
        "domain_x_m": Lx, "domain_y_m": Ly, "inner_box_x_m": bx, "inner_box_y_m": by,
        "cell_inner_m": h_in, "cell_outer_m": h_out,
        "cells_inner": cells_in, "cells_outer": cells_out, "cells_stage1": cells1,
        "dt_s": dt, "dt_limiter": "mct" if dt_mct <= dt_tr else "transit",
        "dt_mct_s": dt_mct, "dt_transit_s": dt_tr,
        "transit_cells_per_step": U * dt / h_in,
        "steps_stage1": steps1, "fnum": fnum,
        "particles_stage1": np1, "particles_stage3": np3,
        "particle_steps_stage1": ps1, "core_hours_stage1": core_h1,
        "core_hours_stage3_per_1000_steps": np3 * 1000 / r["throughput"] / 3600.0,
        "mfp_wall_est_m": lam_w, "mfp_inf_over_wall": lam / lam_w,
        "cells_stage2_upper_bound": cells2_ub,
        "aerof_size_m": L, "aerof_dn_m": dn_aerof, "aerof_bl_layers": nl_aerof,
        "aerof_farfield_L": ff, "aerof_size_max_L": smax, "aerof_nodes_est": nodes_af,
        "aerof_nparts_est": _cb.nparts_for(nodes_af),
        "particles_stage2_ub": np2_ub, "steps_stage2_est": steps2,
        "core_hours_stage2_ub": np2_ub * steps2 / r["throughput"] / 3600.0,
        "steps_stage3_est": n3, "core_hours_stage3_ub": np2_ub * n3 / r["throughput"] / 3600.0,
        "core_hours_dsmc_ub": (ps1 + np2_ub * (steps2 + n3)) / r["throughput"] / 3600.0,
    }


def build(n=200, seed=20261016, pool_paths=DEFAULT_POOLS, ranges=RANGES, rules=RULES):
    pts = design(n, seed, ranges)
    shapes = assign_shapes(n, load_pool(pool_paths), seed + 1)
    rows = []
    for i, (p, sh) in enumerate(zip(pts, shapes)):
        row = {"case": "c%03d_%s" % (i, sh["name"])}
        row.update(estimate(p, sh, rules))
        rows.append(row)
    return rows


def write(rows, out_dir, meta):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "manifest.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (("%.6g" % v) if isinstance(v, float) else v) for k, v in r.items()})
    with open(os.path.join(out_dir, "campaign.json"), "w") as f:
        json.dump(meta, f, indent=1)
    return path


# ---- validation set (DECISIONS M19) ----

CIRCLE = {"name": "circle", "family": "circle", "manifest": "", "rotation_deg": 0.0, "size_m": 1.0,
          "extent_x_m": 1.0, "extent_y_m": 1.0, "area_m2": np.pi / 4}


def altitude_for_mfp(lam_target, lo=80.0, hi=120.0):
    """Altitude [km] in [lo, hi] where SPARTA's air lambda_inf equals lam_target (clamped)."""
    g = _gas.get("air")
    f = lambda h: float(g.mfp(ussa1976(h)[2], ussa1976(h)[0])) - lam_target
    if f(lo) > 0:
        return lo
    if f(hi) < 0:
        return hi
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
    return 0.5 * (lo + hi)


def validation_set(n=10, seed=20261030, pool_paths=DEFAULT_POOLS, ranges=RANGES, rules=RULES,
                   sharp_rotation_deg=15.0, cylinder_D=0.3048):
    """M19: n cases on n different shapes (every family once, the rest from distinct random families),
    conditions from an optimised Latin hypercube adjusted to the extremes -- the lowest-Kn point set to
    the range minimum, the highest to the maximum, the point nearest (Mach min, T_wall max) set exactly
    there -- and the sharp body whose stored rotation is nearest +15 deg; plus the reference air cylinder
    (Mach 10, T_wall 500 K, Kn 1, at the altitude where lambda_inf = D, D = 0.3048 m as in the argon
    validation). Rows carry `set` = validation and `role`."""
    rng = np.random.default_rng(seed)
    pts = design(n, seed, ranges)
    kn = np.array([p["kn"] for p in pts])
    roles = [""] * n
    i_lo, i_hi = int(np.argmin(kn)), int(np.argmax(kn))
    pts[i_lo]["kn"], roles[i_lo] = ranges["kn"][0], "Kn min"
    pts[i_hi]["kn"], roles[i_hi] = ranges["kn"][1], "Kn max"
    (m0, m1), (t0, t1) = ranges["mach"], ranges["t_wall_K"]
    dist = [np.hypot((p["mach"] - m0) / (m1 - m0), (t1 - p["t_wall_K"]) / (t1 - t0)) if i not in (i_lo, i_hi)
            else np.inf for i, p in enumerate(pts)]
    i_m = int(np.argmin(dist))
    pts[i_m]["mach"], pts[i_m]["t_wall_K"], roles[i_m] = m0, t1, "Mach min, T_wall max"

    pool = load_pool(pool_paths)
    fams = sorted({r["family"] for r in pool})
    extra = list(rng.choice([f for f in fams if f != "diamond_sharp"], n - len(fams), replace=False)) \
        if n > len(fams) else []
    picks = fams[:n] + extra
    shapes = []
    for f in picks:
        rows = [r for r in pool if r["family"] == f and r not in shapes]
        if f == "diamond_sharp":
            shapes.append(min(rows, key=lambda r: abs(float(r["rotation_deg"]) - sharp_rotation_deg)))
        else:
            shapes.append(rows[int(rng.integers(len(rows)))])
    order = rng.permutation(n)
    out = []
    for i in range(n):
        sh = shapes[order[i]]
        row = {"case": "v%02d_%s" % (i, sh["name"]), "set": "validation",
               "role": "; ".join(x for x in (roles[i], "sharp +%g deg" % sharp_rotation_deg
                                              if sh["family"] == "diamond_sharp" else "") if x)}
        row.update(estimate(pts[i], sh, rules))
        out.append(row)
    lam_D = cylinder_D * 1.0                                     # Kn 1
    p = {"mach": 10.0, "altitude_km": altitude_for_mfp(lam_D), "kn": 1.0, "t_wall_K": 500.0}
    row = {"case": "v%02d_circle" % n, "set": "validation", "role": "reference air cylinder"}
    row.update(estimate(p, CIRCLE, rules))
    out.append(row)
    return out
