"""Write a gmsh .geo for an extruded 2D shape, and drive the gmsh CLI.

Stage [4a] of PIPELINE.md. Cluster-only: needs the gmsh CLI (see gmsh_env.sh).

Geometry conventions:

  * by default the 2D shape lies in the x-y plane, extruded one layer in +z,
    matching the FRG short-course mesh and AERO-F's freestream convention
    (see MeshParams.extrude_axis)
  * the outer boundary is a single circle, all of it one physical group

ORIENTATION: input curves are **clockwise** (the project convention, M13,
because SPARTA requires it). gmsh's Plane Surface wants its outer loop
counter-clockwise, so this module reverses the curve internally before
writing points. That reversal is a private implementation detail and is not
load-bearing: AERO-F repairs boundary-face and tet orientation itself at load
time (GeoSource.C:340 -> Elem::checkVolume), and did so for 11004 of 21152
faces on the reference circle run while producing correct physics. Station
indices are defined on the *input* (clockwise) curve, never on this reversal.

Physical group names encode a trailing surface id, because sower reads the
surface id from the text after the last underscore in the element-set name
(FluidDomain.C:202-217). Without it the id is 0 and the surface cannot be
targeted by an AERO-F SurfaceData block -- which matters because StickMoving
is an *adiabatic* wall (BcDef.h:23), and only a SurfaceData override promotes
it to isothermal. An adiabatic wall has zero heat flux by definition.

The side planes are SlipFixed rather than Symmetry deliberately: sower maps
"Symmetry" to code 6 (FluidDomain.C:63) but AERO-F defines 6 as
BC_POROUS_WALL_FIXED and 11 as BC_SYMMETRY (BcDef.h), with no remap found on
the read path. Code 2 (SlipFixed) is unambiguous and is physically identical
to a symmetry plane for a 2D-equivalent run.

No Recombine is used, so extruding a triangulated surface yields tetrahedra.
That is required: gmsh2top accepts only element types 2 (tri) and 4 (tet).
"""

import os
import subprocess
from dataclasses import dataclass, asdict, field

import numpy as np

from rarefied.geometry import curves as _curves

_HERE = os.path.dirname(os.path.abspath(__file__))
GMSH_WRAPPER = os.path.join(_HERE, "gmsh_env.sh")

# sower BC names -> (physical group name, physical tag). The tag is the gmsh
# physical id; the id sower actually uses is the integer after the underscore.
GROUP_WALL = ("StickMoving_1", 1)
GROUP_FARFIELD = ("InletFixed_2", 2)
GROUP_SIDE_LO = ("SlipFixed_3", 3)
GROUP_SIDE_HI = ("SlipFixed_4", 4)
GROUP_VOLUME = ("FluidMesh", 100)

SURFACE_GROUPS = [GROUP_WALL, GROUP_FARFIELD, GROUP_SIDE_LO, GROUP_SIDE_HI]


@dataclass
class MeshParams:
    """All lengths are expressed relative to the shape's characteristic
    diameter D (the diameter of the circle of equal area), so the sizing rule
    is scale invariant across a dataset."""

    farfield_factor: float = 20.0    # outer radius   = 20 D
    # 0.05 D, matching the FRG short-course mesh. Governs near-wall element
    # quality: the one-cell extrusion makes tets anisotropic when the span
    # differs greatly from the wall spacing. Measured on the reference circle,
    # aspect ratio median/max was 28.7/288 at 1.0 D versus 7.8/28.5 at 0.05 D.
    thickness_factor: float = 0.05
    size_max_factor: float = 1.0     # far-field target size = 1 D

    # PRIMARY near-wall spacing knob, as a fraction of D. Decision M4 requires
    # this to come from a wall-gradient convergence study (refine until wall
    # heat flux and shear stop changing), NOT from y+ and NOT from the station
    # count. That study has not been run, so case configs carry FILL_IN and the
    # fallback below applies.
    #
    # Fallback when 0: perimeter / n_surf, i.e. the wall cell matches the wall
    # point spacing. Convenient and self-consistent, but it couples mesh
    # resolution to station count, which M4 and M6 need to be independent --
    # so it is a fallback, not the documented path.
    size_min_factor: float = 0.0

    # Number of shared surface stations (M6's registration layer, ~30). Only
    # affects `stations()`; it does not influence the mesh. 0 => every wall node
    # is a station.
    n_station: int = 0

    # Target cell-to-cell growth ratio away from the wall. For a linear size
    # law h(d) = h0 + m*d, the ratio h(d+h)/h(d) at the wall is exactly 1 + m,
    # so the slope *is* the growth rate and DistMax follows from it:
    #     dist_max = (size_max - size_min) / growth_rate
    # Setting DistMax independently (NACA0012.geo uses 2.0 on a unit chord)
    # implies a growth rate of ~0.5, i.e. 50% per cell, which is far too
    # coarse a transition. 0.10-0.20 is the usual range.
    growth_rate: float = 0.15
    dist_max_factor: float = 0.0     # >0 overrides the derived dist_max

    # Which axis the one-cell extrusion runs along; the shape occupies the
    # other two. "z" puts the shape in x-y, which is what AERO-F's freestream
    # convention wants for a 2D-equivalent run: DistTimeState.C:321-323 gives
    #     u = V cos(alpha) cos(beta),  v = V cos(alpha) sin(beta),  w = V sin(alpha)
    # so with Alpha = 0 the flow lies in the x-y plane and w = 0, i.e. nothing
    # crosses the side planes. This also matches the FRG short-course mesh
    # (FolderCases1To4/sources/2DNaca.top, x-y with z in [0, 0.05]).
    # "y" reproduces pavery's NACA0012.geo instead (shape in x-z).
    extrude_axis: str = "z"
    algorithm: int = 6               # 6 = Frontal-Delaunay (better quality)
    optimize: bool = True

    # ---- outer topology -------------------------------------------------
    # "circle": circular farfield from 4 arcs, unstructured interior sized by
    #   the Distance+Threshold field. The general-purpose path; isotropic, so
    #   the near-wall cell is as wide as it is tall.
    # "ogrid":  fully structured transfinite O-grid from the wall to the
    #   farfield, radial spacing set by `dn` and `growth`. This is the only way
    #   to get a wall-normal spacing much finer than the tangential one -- the
    #   isotropic field cannot express that at all. Required for the Mach-10
    #   argon cylinder, where Re_c < 1 needs dn = 9.3e-6 m against a 1.2e-3 m
    #   tangential spacing (a ratio of ~114 at n_surf=256).
    #
    # The O-grid maps wall point i to farfield point i at the same angle, which
    # is exact for a circle but increasingly skewed as the shape departs from
    # one. It is therefore the *cylinder* path; general Bezier shapes stay on
    # "circle". Deliberately not generalised.
    farfield_topology: str = "circle"

    n_radial: int = 0                # radial cells (ogrid only)
    dn: float = 0.0                  # first-cell height in metres (ogrid only)
    # Radial growth ratio. 0 => solve for it from dn, n_radial and the span, so
    # that `dn` is honoured exactly and the last cell lands on the farfield.
    growth: float = 0.0

    # Override D instead of deriving it from the polygon's enclosed area. The
    # discrete polygon under-measures the area it approximates (a 300-gon on a
    # 1 m circle gives D = 0.99996), so for reference cases with an exact known
    # size set this explicitly and keep the derived lengths clean.
    reference_diameter: float = 0.0   # 0 => derive from the enclosed area

    # ---- "extrude" topology only (hybrid BL mesh, see blmesh.py) ---------
    # Here `dn` is the first BL cell height [m] and `growth` the layer-to-layer
    # ratio (default 1.05). The BL block is grown until its total thickness
    # reaches bl_thickness_factor * D, capped at half the tightest concave
    # radius so offsets cannot collide. Beyond it, the isotropic region is held
    # at the BL-edge spacing (outer_size_factor * D; 0 = median BL-edge
    # spacing) out to refine_dist_factor * D, to capture the shock layer. It
    # then grades at `growth_rate` up to size_max_factor * D.
    bl_thickness_factor: float = 0.05
    bl_smooth_max: int = 8           # max Laplacian passes on marching normals
    outer_size_factor: float = 0.0
    refine_dist_factor: float = 0.25
    # Optional axis-aligned refinement box for the extruded (blmesh) outer mesh: (x0, x1, y0, y1, f) with the
    # bounds in units of D and f the size factor applied inside it (0.5 = half the local size). Empty = off.
    # The boundary-layer block marched off the wall is not affected (its spacing is the wall's).
    # 8 entries (x0, x1, y0, y1, f, h0, r0, s): in-box target f*(h0 + s*(r - r0)), h0 and r0 in D (blmesh docstring).
    refine_box: tuple = ()

    def resolve(self, curve):
        """Concrete lengths for a specific curve."""
        d = self.reference_diameter if self.reference_diameter > 0.0 \
            else _curves.characteristic_length(curve)
        per = _curves.perimeter(curve)
        n = len(curve)
        if self.size_min_factor > 0.0:
            size_min = self.size_min_factor * d
            size_min_source = "size_min_factor"
        else:
            size_min = per / n
            size_min_source = "fallback: perimeter/n_surf (see M4 -- should be "
            size_min_source += "set from a wall-gradient convergence study)"
        size_max = self.size_max_factor * d
        if self.dist_max_factor > 0.0:
            dist_max = self.dist_max_factor * d
        else:
            dist_max = (size_max - size_min) / self.growth_rate
        return {
            "characteristic_diameter": d,
            "diameter_from_area": _curves.characteristic_length(curve),
            "perimeter": per,
            "n_surf": n,
            "n_station": self.n_station or n,
            "size_min": size_min,
            "size_min_source": size_min_source,
            "size_max": size_max,
            "dist_max": dist_max,
            # The growth ratio actually implied by the resolved sizes, so an
            # explicit dist_max override cannot silently degrade the grading.
            "implied_growth_rate": (size_max - size_min) / dist_max,
            "farfield_radius": self.farfield_factor * d,
            "thickness": self.thickness_factor * d,
            "extrude_axis": self.extrude_axis,
            # Indices of the two in-plane axes, so quality.py and quicklook.py
            # do not have to re-derive the orientation.
            "plane_axes": (0, 1) if self.extrude_axis == "z" else (0, 2),
            "extrude_axis_index": 2 if self.extrude_axis == "z" else 1,
            "farfield_topology": self.farfield_topology,
        }

    def resolve_ogrid(self, curve, farfield_radius):
        """Radial spacing for the O-grid. Returns None for the circle topology.

        `dn` is treated as the fixed quantity and `growth` is solved for, so the
        first-cell height is honoured exactly -- that is what makes it usable as
        the dial in M4's wall-gradient convergence study. Specifying `growth`
        explicitly instead makes `dn` the derived quantity.
        """
        if self.farfield_topology != "ogrid":
            return None
        if self.n_radial < 1:
            raise ValueError("farfield_topology='ogrid' requires n_radial >= 1")

        # Radial span: farfield radius minus the wall's own radius. For a
        # non-circular shape the span varies with angle; the mean is used for
        # the progression, which is another reason the O-grid is the circle path.
        r_wall = float(np.mean(np.linalg.norm(curve, axis=1)))
        span = farfield_radius - r_wall
        if span <= 0.0:
            raise ValueError("farfield radius %g is inside the shape (mean wall "
                             "radius %g)" % (farfield_radius, r_wall))

        n = self.n_radial
        if self.growth > 0.0:
            growth = self.growth
            dn = span * (growth - 1.0) / (growth ** n - 1.0) if growth != 1.0 \
                else span / n
        elif self.dn > 0.0:
            dn = self.dn
            if abs(dn * n - span) / span < 1e-12:
                growth = 1.0
            else:
                # sum_{k=0}^{n-1} dn*g^k = span. Monotonic in g, so bisect.
                def resid(gr):
                    return dn * (gr ** n - 1.0) / (gr - 1.0) - span
                lo, hi = 1.0 + 1e-12, 4.0
                if resid(hi) < 0.0:
                    raise ValueError(
                        "cannot span %g m in %d cells starting from dn=%g; "
                        "increase n_radial or dn" % (span, n, dn))
                for _ in range(200):
                    mid = 0.5 * (lo + hi)
                    if resid(mid) < 0.0:
                        lo = mid
                    else:
                        hi = mid
                growth = 0.5 * (lo + hi)
        else:
            raise ValueError("farfield_topology='ogrid' requires dn or growth")

        return {
            "n_radial": n,
            "dn": dn,
            "growth": growth,
            "radial_span": span,
            "mean_wall_radius": r_wall,
            "last_cell": dn * growth ** (n - 1),
            # gmsh's Progression applies the ratio between successive intervals
            # on the transfinite curve, so it is the same `growth`.
            "n_radial_nodes": n + 1,
            # Quads in the 2D plane, for comparison against a reference grid
            # (Lofthouse used 32768). Each becomes 2 triangles, and each
            # triangle prism becomes 3 tets -- both forced, see write_geo.
            "cells_2d": len(curve) * n,
            "tets_estimate": len(curve) * n * 6,
        }


def stations(curve, n_station=0):
    """Indices into `curve` of the shared surface stations (M6).

    Stations are a coarse, evenly-spaced subsample of the wall points, so every
    station id is an *exact mesh node* -- stage [4c] can read the base state at
    a station directly, with no interpolation. Index 0 is the +x-ray anchor
    established by `curves.anchor_origin`, so ids are reproducible across
    shapes and comparable to the SPARTA side.

    Deliberately separate from mesh resolution: `n_surf` sets how well the wall
    is resolved (M4's convergence study), `n_station` sets how many points the
    two solvers register against (M6's ~30). Returns all wall indices when
    n_station is 0 or >= n_surf.
    """
    n = len(curve)
    if n_station <= 0 or n_station >= n:
        return np.arange(n)
    step = n / float(n_station)
    return np.unique(np.floor(np.arange(n_station) * step).astype(int))


def write_geo(path, curve, params=None):
    """Write the .geo for `curve` (clockwise). Returns the resolved geometry dict.

    `curve` must be in the project's clockwise convention (M13). gmsh wants a
    counter-clockwise outer loop, so the point order is reversed here before
    writing; see the module docstring for why that is safe and why station
    indices stay defined on the clockwise input.
    """
    params = params or MeshParams()
    g = params.resolve(curve)
    n = g["n_surf"]
    R = g["farfield_radius"]

    # Reverse CW -> CCW for gmsh only. Kept local to this function so nothing
    # downstream can mistake it for the canonical ordering.
    if _curves.signed_area(curve) < 0.0:
        curve = curve[::-1]
        g["gmsh_point_order"] = "reversed from clockwise input for gmsh"
    else:
        g["gmsh_point_order"] = "input was already counter-clockwise"

    # Point/curve tag layout. Everything is explicit so the Extrude return
    # list can be indexed deterministically (see below).
    p_shape = list(range(1, n + 1))            # 1 .. n
    l_shape = list(range(1, n + 1))            # 1 .. n
    p_ctr = n + 1
    p_far = [n + 2, n + 3, n + 4, n + 5]
    l_far = [n + 1, n + 2, n + 3, n + 4]

    # Map plane coords (u, v) into 3D, and the extrusion vector.
    if g["extrude_axis"] == "z":
        def xyz(u, v):
            return (u, v, 0.0)
        ext = "0.0, 0.0, %.17g" % g["thickness"]
        plane_label = "x-y plane, z = 0"
    else:
        def xyz(u, v):
            return (u, 0.0, v)
        ext = "0.0, %.17g, 0.0" % g["thickness"]
        plane_label = "x-z plane, y = 0"

    L = []
    a = L.append
    a("// Extruded 2D shape mesh -- generated by rarefied.aerof.geo")
    a("// Do not edit by hand; regenerate from the curve instead.")
    a("SetFactory(\"Built-in\");")
    a("")
    a("// ---- shape boundary (%s) ----" % plane_label)
    for i, (u, v) in enumerate(curve):
        a("Point(%d) = {%.17g, %.17g, %.17g};" % ((p_shape[i],) + xyz(u, v)))
    a("")
    for i in range(n):
        a("Line(%d) = {%d, %d};" % (l_shape[i], p_shape[i], p_shape[(i + 1) % n]))
    a("")
    # Two nodes per segment pins the wall nodes to exactly the curve points,
    # so the wall discretisation is exactly n_surf points at known locations.
    a("Transfinite Curve {%d:%d} = 2;" % (l_shape[0], l_shape[-1]))
    a("Curve Loop(1) = {%d:%d};" % (l_shape[0], l_shape[-1]))
    a("")

    og = params.resolve_ogrid(curve, R)
    if og is not None:
        g["ogrid"] = og
        # ---- structured O-grid --------------------------------------------
        # Farfield points sit at the SAME angles as the wall points, so radial
        # lines are truly radial for a circle. n_surf laterals, not 4 arcs.
        p_far_o = [n + 1 + i for i in range(n)]          # n+1 .. 2n
        l_far_o = [n + 1 + i for i in range(n)]          # farfield arcs
        l_rad = [2 * n + 1 + i for i in range(n)]        # radial lines
        ang = np.arctan2(curve[:, 1], curve[:, 0])

        a("// ---- farfield ring, one point per wall point (O-grid) ----")
        for i in range(n):
            u, v = R * np.cos(ang[i]), R * np.sin(ang[i])
            a("Point(%d) = {%.17g, %.17g, %.17g};" % ((p_far_o[i],) + xyz(u, v)))
        a("")
        for i in range(n):
            a("Line(%d) = {%d, %d};" % (l_far_o[i], p_far_o[i],
                                        p_far_o[(i + 1) % n]))
        a("")
        a("// radial lines: wall_i -> farfield_i")
        for i in range(n):
            a("Line(%d) = {%d, %d};" % (l_rad[i], p_shape[i], p_far_o[i]))
        a("")
        a("// Progression makes dn EXACT rather than requested: this is what")
        a("// lets dn be the dial in M4's wall-gradient convergence study.")
        a("Transfinite Curve {%d:%d} = %d Using Progression %.17g;"
          % (l_rad[0], l_rad[-1], og["n_radial_nodes"], og["growth"]))
        a("Transfinite Curve {%d:%d} = 2;" % (l_far_o[0], l_far_o[-1]))
        a("")
        # A closed ring cannot be a single transfinite surface (transfinite
        # needs 3-4 corners), so split it into sectors. The seams are internal
        # and conformal automatically because every radial line carries the
        # same node count.
        n_sec = 4
        if n % n_sec:
            raise ValueError("n_surf=%d must be divisible by %d for the O-grid "
                             "sector split" % (n, n_sec))
        per_sec = n // n_sec
        a("// ring split into %d transfinite sectors (a ring has no 4 corners)"
          % n_sec)
        surf_ids = []
        for s in range(n_sec):
            i0 = s * per_sec
            i1 = i0 + per_sec                       # exclusive; wraps at n
            sid = 100 + s
            surf_ids.append(sid)
            wall_seg = [l_shape[(i0 + k) % n] for k in range(per_sec)]
            far_seg = [l_far_o[(i0 + k) % n] for k in range(per_sec)]
            # Loop: wall arc forward, radial out at the end, farfield arc back,
            # radial in at the start.
            parts = ["%d" % c for c in wall_seg]
            parts += ["%d" % l_rad[i1 % n]]
            parts += ["-%d" % c for c in reversed(far_seg)]
            parts += ["-%d" % l_rad[i0]]
            a("Curve Loop(%d) = {%s};" % (sid, ", ".join(parts)))
            a("Plane Surface(%d) = {%d};" % (sid, sid))
            a("Transfinite Surface {%d} = {%d, %d, %d, %d};"
              % (sid, p_shape[i0], p_shape[i1 % n],
                 p_far_o[i1 % n], p_far_o[i0]))
        a("")
        a("// No Recombine: each structured quad splits into 2 triangles, so")
        a("// gmsh2top's type-2/4-only restriction holds by construction.")
        a("Mesh.Algorithm = %d;" % params.algorithm)
        g["ogrid_surface_ids"] = surf_ids
        g["ogrid_farfield_lines"] = [l_far_o[0], l_far_o[-1]]
    else:
        a("// ---- farfield circle ----")
        a("Point(%d) = {%.17g, %.17g, %.17g};" % ((p_ctr,) + xyz(0.0, 0.0)))
        a("Point(%d) = {%.17g, %.17g, %.17g};" % ((p_far[0],) + xyz(R, 0.0)))
        a("Point(%d) = {%.17g, %.17g, %.17g};" % ((p_far[1],) + xyz(0.0, R)))
        a("Point(%d) = {%.17g, %.17g, %.17g};" % ((p_far[2],) + xyz(-R, 0.0)))
        a("Point(%d) = {%.17g, %.17g, %.17g};" % ((p_far[3],) + xyz(0.0, -R)))
        for i in range(4):
            a("Circle(%d) = {%d, %d, %d};" % (
                l_far[i], p_far[i], p_ctr, p_far[(i + 1) % 4]))
        a("Curve Loop(2) = {%d, %d, %d, %d};" % tuple(l_far))
        a("")
        a("// outer loop first, shape as a hole")
        a("Plane Surface(1) = {2, 1};")
        a("")
        a("// ---- size field: fine at the wall, ramping outward ----")
        a("Field[1] = Distance;")
        a("Field[1].CurvesList = {%d:%d};" % (l_shape[0], l_shape[-1]))
        a("Field[1].Sampling = 3;")
        a("Field[2] = Threshold;")
        a("Field[2].InField = 1;")
        a("Field[2].SizeMin = %.17g;" % g["size_min"])
        a("Field[2].SizeMax = %.17g;" % g["size_max"])
        a("Field[2].DistMin = 0.0;")
        a("Field[2].DistMax = %.17g;" % g["dist_max"])
        a("Background Field = 2;")
        a("")
        a("// The field is the only size source; otherwise gmsh propagates the")
        a("// fine wall spacing outward and the element count explodes.")
        a("Mesh.MeshSizeExtendFromBoundary = 0;")
        a("Mesh.MeshSizeFromPoints = 0;")
        a("Mesh.MeshSizeFromCurvature = 0;")
        a("Mesh.Algorithm = %d;" % params.algorithm)
    a("Mesh.ElementOrder = 1;")
    a("Mesh.Optimize = %d;" % (1 if params.optimize else 0))
    a("Mesh.MshFileVersion = 2.2;  // gmsh2top cannot read 4.1")
    a("")
    a("// ---- extrude one layer in +%s (no Recombine => tetrahedra) ----"
      % g["extrude_axis"])

    if og is not None:
        # Extruding sector-by-sector keeps each sector's Extrude return list
        # short and individually indexable. Per sector, the boundary curve
        # order matches its Curve Loop: per_sec wall lines, 1 radial, per_sec
        # farfield lines (reversed), 1 radial. Radial laterals are INTERNAL
        # sector seams and belong to no physical group.
        a("// one Extrude per sector; radial laterals are internal seams")
        vols, tops, walls, fars = [], [], [], []
        for s, sid in enumerate(surf_ids):
            v = "o%d" % s
            a("%s[] = Extrude {%s} { Surface{%d}; Layers{1}; };" % (v, ext, sid))
            tops.append("%s[0]" % v)
            vols.append("%s[1]" % v)
            # laterals start at index 2, in Curve Loop order
            walls.append("%s[{2:%d}]" % (v, 2 + per_sec - 1))
            fars.append("%s[{%d:%d}]" % (v, 2 + per_sec + 1,
                                         2 + per_sec + 1 + per_sec - 1))
        a("")
        a("Physical Surface(\"%s\", %d) = {%s};"
          % (GROUP_WALL[0], GROUP_WALL[1], ", ".join(walls)))
        a("Physical Surface(\"%s\", %d) = {%s};"
          % (GROUP_FARFIELD[0], GROUP_FARFIELD[1], ", ".join(fars)))
        a("Physical Surface(\"%s\", %d) = {%s};"
          % (GROUP_SIDE_LO[0], GROUP_SIDE_LO[1],
             ", ".join(str(x) for x in surf_ids)))
        a("Physical Surface(\"%s\", %d) = {%s};"
          % (GROUP_SIDE_HI[0], GROUP_SIDE_HI[1], ", ".join(tops)))
        a("Physical Volume(\"%s\", %d) = {%s};"
          % (GROUP_VOLUME[0], GROUP_VOLUME[1], ", ".join(vols)))
    else:
        a("out[] = Extrude {%s} { Surface{1}; Layers{1}; };" % ext)
        a("")
        # Extrude returns: out[0] = top surface, out[1] = volume, then one
        # lateral surface per boundary curve in the order the curve loops were
        # declared on Plane Surface(1) -- here loop 2 (4 farfield arcs) then
        # loop 1 (n lines). This ordering is ASSUMED; quality.py verifies it by
        # comparing each group's area against its analytic value.
        i_far0, i_far1 = 2, 5
        i_wall0, i_wall1 = 6, 6 + n - 1
        a("// out[0] = top surface, out[1] = volume, out[2:] = lateral surfaces")
        a("// lateral order follows Plane Surface(1) = {2, 1}: farfield then shape")
        a("Physical Surface(\"%s\", %d) = {out[{%d:%d}]};" % (
            GROUP_WALL[0], GROUP_WALL[1], i_wall0, i_wall1))
        a("Physical Surface(\"%s\", %d) = {out[{%d:%d}]};" % (
            GROUP_FARFIELD[0], GROUP_FARFIELD[1], i_far0, i_far1))
        a("Physical Surface(\"%s\", %d) = {1};"
          % (GROUP_SIDE_LO[0], GROUP_SIDE_LO[1]))
        a("Physical Surface(\"%s\", %d) = {out[0]};"
          % (GROUP_SIDE_HI[0], GROUP_SIDE_HI[1]))
        a("Physical Volume(\"%s\", %d) = {out[1]};"
          % (GROUP_VOLUME[0], GROUP_VOLUME[1]))
    a("")

    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")

    g["geo_file"] = path
    g["params"] = asdict(params)
    return g


def run_gmsh(geo_path, msh_path, log_path=None, timeout=3600, dim=3):
    """Mesh a .geo into MSH 2.2 by invoking the gmsh CLI in its own module env.

    gmsh is never imported into this process: gmsh/4.10.1 forces gcc/10.1.0,
    which breaks the py312 numpy stack this pipeline runs on. `dim` is the
    mesh dimension (3 for the fluid volume, 2 for the structural strip).
    """
    cmd = [GMSH_WRAPPER, "-%d" % dim, geo_path, "-format", "msh2", "-o", msh_path]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, timeout=timeout)
    if log_path:
        with open(log_path, "w") as f:
            f.write(" ".join(cmd) + "\n\n" + proc.stdout)
    if proc.returncode != 0:
        tail = "\n".join(proc.stdout.strip().splitlines()[-25:])
        raise RuntimeError("gmsh failed (exit %d):\n%s" % (proc.returncode, tail))
    if not os.path.exists(msh_path):
        raise RuntimeError("gmsh reported success but wrote no mesh: %s" % msh_path)

    warnings = [ln for ln in proc.stdout.splitlines()
                if "Warning" in ln or "Error" in ln]
    return {"log": proc.stdout, "warnings": warnings}
