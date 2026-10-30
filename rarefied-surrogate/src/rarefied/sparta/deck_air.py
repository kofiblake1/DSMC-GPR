"""SPARTA decks for one case, stage 1 (stages 2/3 reuse WALL and COMMON).

Gas is a parameter (GASES): non-reacting N2/O2 air (campaign default) or argon
(the Mach 10 argon-cylinder validation). The mixture ID is a template field
{mix}, so stages 2 and 3 read it back from <case>/case_gas.json.

Stage 1 (in.stage1): steady state from a freestream start.
  * base grid at ~lambda_inf; the inner box (shape extents x 1.2) is refined
    to h_inner by NESTED region refinements, 2x2 per level, each level's box
    the inner box padded by two of that level's cells (static and region-based,
    as in the BEAM_LOCKIN PHASE_0R decks; no value-driven adaptation). One
    level is the old create_grid ... levels 2 region case; several are needed
    at high Kn, where the body is smaller than one lambda_inf cell;
  * write_grid right after the grid is built, plus a grid description file, so
    the per-cell dumps convert with grid2paraview_plus (ParaView);
  * per-cell particle weighting (global weight cell volume): fnum = n_inf / ppc;
  * time-averaged per-species nrho, thermal temperature, lambda, tau, knall
    per cell (input to stage-2 sizing) and per-surface-element averages
    (n nflux nflux_incident mflux fx fy press px py shx shy ke etot; element i
    = wall segment i), total-force history, write_restart at the end.

Computes, fixes, collide/surf_collide settings and emits are not stored in a
restart file, so stages 2 and 3 re-specify them (as in the PHASE_2R decks).
"""

import json
import os
import shutil

import numpy as np

from rarefied import campaign as _campaign
from rarefied.geometry import curves as _curves
from rarefied.sparta.deck import SPARTA_DATA, write_surf

AVG_EVERY, AVG_REPEAT = 10, 100          # ave/grid sampling: Nfreq = 1000 steps

GASES = {
    "air": {"mix": "air", "files": {"air.species": None, "air.vss": None},
            "gas": "species             air.species N2 O2\n"
                   "mixture             air N2 O2 vstream {U_inf:.10g} 0 0 temp {T_inf:.10g} group air\n"
                   "mixture             air N2 frac 0.79\n"
                   "mixture             air O2 frac 0.21\n",
            "collide": "collide             vss air air.vss\n"
                       "collide_modify      vremax 1000 yes rotate smooth vibrate no\n"},
    # VHS argon (alpha = 1): mu_ref 5.07e-5 Pa s at 1000 K, omega 0.734 -- the
    # transport the argon-cylinder AERO-F decks use; SPARTA's stock ar.species
    # (m = 6.63e-26 kg; the old example's file had 6.36e-26 and molwt 18)
    "argon": {"mix": "argon", "files": {"ar.species": None, "argon.vss": "Ar 3.595e-10 0.734 1000.0 1.0\n"},
              "gas": "species             ar.species Ar\n"
                     "mixture             argon Ar vstream {U_inf:.10g} 0 0 temp {T_inf:.10g} group argon\n",
              "collide": "collide             vss argon argon.vss\n"
                         "collide_modify      vremax 1000 yes\n"},
}

WALL = """\
# ---- collisions and wall (NOT stored in a restart; needed before adapt_grid) ----
{collide}surf_collide        wall diffuse {T_wall:.10g} 1.0
surf_modify         all collide wall
"""

COMMON = """\
# ---- inflow, averages, output (NOT stored in a restart: re-specified) ----
fix                 in emit/face {mix} xlo ylo yhi twopass
timestep            {dt:.6g}

# ---- per-cell averages: per-species nrho, thermal T, lambda / tau / knall ----
compute             NRHO grid all species nrho
compute             THERM thermal/grid all {mix} temp press
compute             FLOW grid all {mix} u v nrho massrho
fix                 AVGN ave/grid all {every} {repeat} {nfreq} c_NRHO[*]
fix                 AVG ave/grid all {every} {repeat} {nfreq} c_THERM[*] c_FLOW[*]
compute             LAM lambda/grid f_AVGN[*] f_AVG[1] lambda tau knall
# columns: id xc yc nrho per species | temp press u v nrho massrho | lambda tau knall
dump                GRID grid all {nfreq} {out}/grid.*.dump id xc yc f_AVGN[*] f_AVG[*] c_LAM[*]
dump_modify         GRID pad 9

# ---- per-surface-element averages (element i = wall segment i) and forces ----
compute             SF surf all {mix} n nflux nflux_incident mflux fx fy press px py shx shy ke etot
fix                 SFA ave/surf all 1 {nfreq} {nfreq} c_SF[*]
# columns: id | n nflux nflux_incident mflux fx fy press px py shx shy ke etot
dump                SURF surf all {nfreq} {out}/surf.*.dump id f_SFA[*]
dump_modify         SURF pad 9
compute             FORCE reduce sum f_SFA[5] f_SFA[6]
variable            fx equal c_FORCE[1]
variable            fy equal c_FORCE[2]
variable            st equal step
variable            tm equal time
variable            npart equal np
fix                 FPR print {nfreq} "${{st}} ${{tm}} ${{fx}} ${{fy}} ${{npart}}" file {out}/forces.dat screen no title "step time fx fy np"

fix                 bal balance 1000 1.1 rcb part
stats               200
stats_style         step cpu np nattempt ncoll nscoll nscheck ngrid
"""

STAGE1 = """\
# {case}: stage 1 (steady state).  Generated by rarefied.sparta.deck_air.
# {desc}
# lambda_inf {lam:.4g} m, L {L:.4g} m; cells {h_out:.4g} m outside, {h_in:.4g} m in the inner box ({levels} level(s)).
seed                {seed}
dimension           2
log                 {out}/log.stage1
boundary            o o p
global              gridcut 0.0 comm/sort yes surfmax 2000
create_box          {x0:.10g} {x1:.10g} {y0:.10g} {y1:.10g} -0.5 0.5
create_grid         {nx} {ny} 1
{refine}
balance_grid        rcb cell
write_grid          {out}/grid.stage1.sparta
global              nrho {n_inf:.10g} fnum {fnum:.10g}
global              weight cell volume
read_surf           {surf} particle check
{gas}{wall}{common}
create_particles    {mix} n 0
run                 {steps}
write_restart       {out}/stage1.restart
"""


def _block(lo, hi, h):
    """Snap [lo, hi] outward to a multiple of h, centred; returns (lo, hi, n)."""
    n = int(np.ceil((hi - lo) / h - 1e-9))
    c = 0.5 * (lo + hi)
    return c - 0.5 * n * h, c + 0.5 * n * h, n


def gas_spec(case_dir):
    """Gas name and mixture ID of a case (written by write_case)."""
    p = os.path.join(case_dir, "case_gas.json")
    return json.load(open(p)) if os.path.exists(p) else {"gas": "air", "mix": "air"}


def wall_block(gas, T_wall):
    return WALL.format(collide=GASES[gas]["collide"], T_wall=T_wall)


def write_grid_desc(path, domain, grid_file):
    """grid2paraview_plus grid description (as EXAMPLE_BEAM/file.txt)."""
    x0, x1, y0, y1 = domain
    with open(path, "w") as f:
        f.write("dimension 2\ncreate_box %.10g %.10g %.10g %.10g -0.5 0.5\nread_grid %s\n"
                % (x0, x1, y0, y1, grid_file))
    return path


def write_case(row, out_dir, curve=None, gas="air", n_surf=512, seed=12345, desc=None):
    """Surface, species/VSS files and in.stage1 for a case row (campaign
    manifest row, or the same keys for a hand-built case). `curve`: wall
    polyline (any orientation); default = rebuild the my_shapes shape at L."""
    os.makedirs(os.path.join(out_dir, "out"), exist_ok=True)
    strings = ("case", "shape", "family", "shape_manifest", "dt_limiter", "set", "role")
    f = {k: (v if k in strings else float(v)) for k, v in row.items() if v not in (None, "")}
    L, lam = f["L_m"], f["mfp_inf_m"]
    G = GASES[gas]

    # shape: same front-end as the AERO-F pipeline (CW, recentred, station 0
    # on the +x ray), so SPARTA point i = AERO-F wall node i
    if curve is None and row.get("shape") == "circle":          # reference cylinder of diameter L
        t = np.linspace(0, 2 * np.pi, n_surf, endpoint=False)
        curve = 0.5 * L * np.column_stack((np.cos(t), np.sin(t)))
    elif curve is None:
        from rarefied.geometry import my_shapes_bridge
        curve, _ = my_shapes_bridge.from_manifest(row["shape"], row["shape_manifest"], size=L, n_out=n_surf)
    curve, _ = _curves.prepare(np.asarray(curve, float), len(curve), resample_curve=False, min_seg_frac=1e-6)
    surf = "%s.surf" % row["case"]
    write_surf(os.path.join(out_dir, surf), curve, row["case"])
    for fn, text in G["files"].items():
        if text is None:
            shutil.copy(os.path.join(SPARTA_DATA, fn), os.path.join(out_dir, fn))
        else:
            open(os.path.join(out_dir, fn), "w").write(text)

    # domain: the curve's own bbox plus the margins, snapped to h_out
    h_in, h_out = f["cell_inner_m"], f["cell_outer_m"]
    (xmin, ymin), (xmax, ymax) = curve.min(0), curve.max(0)
    ex, ey = xmax - xmin, ymax - ymin
    R = _campaign.RULES
    up, dn, lat = _campaign.margins(L, lam, R)
    x0, x1, nx = _block(xmin - up, xmax + dn, h_out)
    y0, y1, ny = _block(ymin - lat, ymax + lat, h_out)

    # nested inner refinement: J levels of 2x2, level j's box = inner box padded
    # by two of its own child cells per remaining level (graded, outermost first)
    J = max(1, int(np.ceil(np.log2(h_out / h_in) - 1e-9)))
    cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    hx, hy = 0.5 * R["inner_box_factor"] * ex, 0.5 * R["inner_box_factor"] * ey
    refine, boxes = [], []
    for j in range(1, J + 1):
        hc = h_out / 2 ** j
        pad = 2 * hc * (J - j) + 0.5 * hc
        b = (max(x0, cx - hx - pad), min(x1, cx + hx + pad), max(y0, cy - hy - pad), min(y1, cy + hy + pad))
        boxes.append(b)
        refine.append("region              INNER%d block %.10g %.10g %.10g %.10g INF INF" % (j, *b))
        refine.append("adapt_grid          all refine random 1.0 0.0 region INNER%d one cells 2 2 1" % j)

    fnum = f["n_inf"] / R["ppc_stage1"]    # per-cell weighting: ppc freestream particles in every cell
    nfreq = AVG_EVERY * AVG_REPEAT
    steps = int(np.ceil(f["steps_stage1"] / nfreq) * nfreq)   # end on an averaging boundary
    if desc is None:
        desc = "Mach %.4g, %.4g km, Kn %.4g, T_wall %.4g K; %s." % (
            f["mach"], f.get("altitude_km", float("nan")), f["kn"], f["T_wall_K"], gas)
    vals = dict(case=row["case"], desc=desc, lam=lam, L=L, h_in=h_out / 2 ** J, h_out=h_out,
                levels=J, seed=seed, out="out", x0=x0, x1=x1, y0=y0, y1=y1, nx=nx, ny=ny,
                refine="\n".join(refine), n_inf=f["n_inf"], fnum=fnum, surf=surf, mix=G["mix"],
                gas=G["gas"].format(U_inf=f["U_inf"], T_inf=f["T_inf_K"]),
                wall=wall_block(gas, f["T_wall_K"]),
                common=COMMON.format(mix=G["mix"], dt=f["dt_s"], every=AVG_EVERY, repeat=AVG_REPEAT,
                                     nfreq=nfreq, out="out"),
                steps=steps)
    with open(os.path.join(out_dir, "in.stage1"), "w") as fh:
        fh.write(STAGE1.format(**vals))
    write_grid_desc(os.path.join(out_dir, "out", "grid_desc.stage1.txt"), (x0, x1, y0, y1), "grid.stage1.sparta")
    info = {"gas": gas, "mix": G["mix"], "domain": [x0, x1, y0, y1], "nx": nx, "ny": ny,
            "inner_boxes": boxes, "levels": J, "h_inner_m": h_out / 2 ** J, "h_outer_m": h_out,
            "steps": steps, "fnum": fnum, "n_surf": len(curve), "surf": surf, "U_inf": f["U_inf"],
            "dt_s": f["dt_s"]}
    with open(os.path.join(out_dir, "case_gas.json"), "w") as fh:
        json.dump(info, fh, indent=1)
    return {"in": os.path.join(out_dir, "in.stage1"), **info}
