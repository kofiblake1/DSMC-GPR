"""Two-step AERO-F decks for supersonic and hypersonic cases.

The settings come verbatim from the hand-tuned argon run
($SCRATCH/rs_argon_run24/simulations/argon_cylinder_kn0p002), the first setup
in this project that converged. fluidfile.py's single Case2-derived deck did
not.

  step 1, FluidFileABL:
    * InitialConditions = ArtificialBoundaryLayer, a laminar profile built
      from the full-band nondimensional wall strip (structtop's _struct_nd.top);
    * RotatedRiemann (HLLE x3), first-order Constant reconstruction;
    * implicit Hybrid CFL ramp up to 25, Approximate Jacobian;
    * 500 iterations.
    It writes references/Solution.bin and Restart.data.

  step 2, FluidFileABL2:
    * restarts from step 1, with the ABL block commented out;
    * Linear reconstruction, PreComputeLimiter = On (the limiter is frozen)
      and RotatedRiemann PreCompute = On;
    * Exact Jacobian, CflMax 1000, FailSafe AlwaysOn;
    * Eps 1e-18, up to 2000 iterations.

Only case-dependent values are substituted:
  * case name and paths;
  * freestream and gas constants, wall temperature and ReferenceState.Length;
  * the ABL origin, placed `abl_offset_factor * D` upstream of the most
    upstream wall node along the flow direction, so (Q - P0).d > 0 at every
    wall node (run24: 0.6 mm at D = 0.3048 m).
Every solver setting is left exactly as tuned.
"""

import os
import string

import numpy as np

_TEMPLATES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates")
STEP_FILES = {1: ("FluidFileABL1.tmpl", "FluidFileABL"),
              2: ("FluidFileABL2.tmpl", "FluidFileABL2")}

# Freestream / gas of the run24 decks (Mach-10 argon, Kn_inf ~ 0.01 at D = 0.3048 m).
RUN24_FLOW = {
    "gas": "argon",
    "mach": 10.0, "alpha": 0, "beta": 0,
    "density": 2.817e-5, "pressure": 1.1727, "temperature": 200.0,
    "wall_temperature": 500,
    "gamma": 1.67, "gas_constant": 208.13, "prandtl": 0.67,
    "sutherland_constant": 1.822e-06, "sutherland_reference_temperature": 114,
}


# run24's MinimumThickness 0.0075 m at D = 0.3048 m, as a fraction of the reference length (the deck
# value is dimensional, so a fixed 0.0075 m would be 0.75 L on a 1 cm body)
ABL_MIN_THICKNESS_L = 0.0075 / 0.3048


def _fmt(v):
    if isinstance(v, (int, np.integer)):
        return "%d" % v
    if isinstance(v, (float, np.floating)):
        return "%.10g" % v
    return str(v)


def abl_origin(le_xyz, flow_dir, ref_length, offset_factor=0.002):
    d = np.asarray(flow_dir, float)
    d = d / np.linalg.norm(d)
    return np.asarray(le_xyz, float) - offset_factor * ref_length * d, d


def render(step, case, flow, ref_length, le_xyz, flow_dir, abl_triangleset,
           abl_offset_factor=0.002):
    tmpl, _ = STEP_FILES[step]
    with open(os.path.join(_TEMPLATES, tmpl)) as f:
        t = string.Template(f.read())
    x0, d = abl_origin(le_xyz, flow_dir, ref_length, abl_offset_factor)
    vals = {k: _fmt(v) for k, v in flow.items()}
    vals.update({
        "case": case,
        "ref_length": "%.10g" % ref_length,      # full precision: campaign L spans ~0.5 mm - 100 m
        "abl_triangleset": abl_triangleset,
        "abl_x0": "%.10g" % x0[0], "abl_y0": "%.10g" % x0[1], "abl_z0": "%.10g" % x0[2],   # dimensional, m
        "abl_min_thickness": "%.10g" % (ABL_MIN_THICKNESS_L * ref_length),
        "abl_x1": _fmt(float(d[0])), "abl_y1": _fmt(float(d[1])), "abl_z1": _fmt(float(d[2])),
        "abl_x0_comment": "%.2g mm upstream of the LE wall node (%.10g, %.10g): keeps "
                          "(Q-P0).d > 0, so sqrt() never sees a negative"
                          % (1e3 * abl_offset_factor * ref_length, le_xyz[0], le_xyz[1]),
    })
    return t.substitute(vals)


def write_case_decks(sim_dir, case, flow, ref_length, le_xyz, flow_dir,
                     abl_triangleset, abl_offset_factor=0.002):
    """Write FluidFileABL and FluidFileABL2 into `sim_dir`. Returns the paths."""
    os.makedirs(sim_dir, exist_ok=True)
    out = []
    for step in (1, 2):
        path = os.path.join(sim_dir, STEP_FILES[step][1])
        with open(path, "w") as f:
            f.write(render(step, case, flow, ref_length, le_xyz, flow_dir,
                           abl_triangleset, abl_offset_factor))
        out.append(path)
    return out
