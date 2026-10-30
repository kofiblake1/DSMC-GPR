# Case config schema

One YAML per case in `config/cases/`. Consumed by `scripts/gen_mesh.py`
(stage [4a]); explicit command-line flags always override the file.

Sections: `geometry` and `mesh` drive the mesher; `flow` and the optional
`solver` drive the AERO-F input deck, which `aerof/fluidfile.py` generates from
this same file. `targets` holds reference values for the section-9 comparison.
One config therefore now describes a whole case.

`FILL_IN` marks a value that must come from a study that has not been run.
Leaving it as `FILL_IN` (or 0, where that triggers a documented fallback) is
correct; guessing a plausible number is not.

---

## `name`
Case identifier. Becomes the output directory under `$MESH_RUN_ROOT` and the
stem of every artifact.

## `geometry`

| field | meaning |
|---|---|
| `source` | `circle` (analytic, exact — the validation target) or `bezier` (random, from the upstream `shapes` package via `$SHAPES_DIR`) |
| `diameter` | metres. `circle` only. |
| `n_surf` | wall points = **mesh wall nodes**. Sets how well the wall is resolved. `Transfinite Curve {…} = 2` pins the mesh nodes to exactly these points, so this is also the wall discretisation. |
| `n_station` | **shared surface stations** (M6's DSMC↔CFD registration layer, ~30). A coarse subsample of the wall nodes, so every station id is an exact mesh node and stage [4c] needs no interpolation. `0` ⇒ every wall node is a station. |

`n_surf` and `n_station` are **deliberately independent**. M4 sets wall
resolution from a gradient convergence study; M6 sets station count from the
registration requirement. Earlier code derived the near-wall cell size as
`perimeter / n_surf`, which coupled them — that coupling is now a fallback
only (see `size_min_factor`).

Curves are **clockwise**, with station 0 anchored where the +x ray from the
area centroid crosses the surface (decision M13). Shapes whose +x ray crosses
more than once are **rejected** by `curves.validate` — the station origin would
be ambiguous. That is consistent with M10's convex-body scope.

## `mesh`

Every length is a fraction of the characteristic diameter **D** (the diameter
of the circle of equal area), so the sizing rule is scale-invariant across a
geometry sweep. That invariance is the point: it keeps the discretisation bias
consistent from shape to shape, which is what M4 actually requires of the base
predictor.

| field | meaning |
|---|---|
| `reference_diameter` | pin D to an exact value instead of deriving it from the enclosed area. `0` ⇒ derive. Use it for reference cases: a 300-gon on a 1 m circle measures D = 0.99996, which would make every derived length untidy. |
| `size_min_factor` | **near-wall cell size / D.** Per M4 this must come from a wall-gradient convergence study (refine until wall heat flux and shear stop changing) — *not* from y⁺, and *not* from the station count. `0` ⇒ fall back to `perimeter / n_surf`. The resolved value and which path produced it are both recorded in the run record as `size_min` / `size_min_source`. |
| `size_max_factor` | far-field target cell size / D. |
| `growth_rate` | target cell-to-cell growth ratio away from the wall. `dist_max` is **derived** from it as `(size_max - size_min) / growth_rate`, because for a linear size law `h(d) = h₀ + m·d` the growth ratio at the wall is exactly `m`. Setting `dist_max` independently (as `NACA0012.geo` does, at 2.0 on a unit chord) implies ~50% growth per cell. 0.10–0.20 is the usual range. |
| `farfield_factor` | outer radius / D. **Stand-in:** M4 says this should be keyed to the shock-standoff correlation; 20 is a fixed value that was adequate for the cases run so far. |
| `thickness_factor` | extrusion span / D. Governs near-wall element quality, because the one-cell extrusion makes tets anisotropic when the span differs greatly from the wall spacing. Measured: at `1.0` the aspect ratio is median 29 / max 288; at `0.05` it is median 7.8 / max 28.5. |
| `extrude_axis` | `z` (shape in x–y) or `y` (shape in x–z). **`z` is required for AERO-F**: the freestream is `u = V cos α cos β`, `v = V cos α sin β`, `w = V sin α` (`DistTimeState.C:321-323`), so with `Alpha = 0` the flow lies in x–y and `w = 0`, meaning nothing crosses the side planes. `y` reproduces `NACA0012.geo`'s orientation instead and would send the flow through them. |
| `algorithm` | gmsh 2D meshing algorithm; 6 = Frontal-Delaunay. |
| `optimize` | run gmsh's mesh optimiser. |
| `farfield_topology` | `circle` (default) or `ogrid`. See below. |
| `n_radial` | O-grid radial cells. |
| `dn` | O-grid first-cell height in **metres** (not a fraction of D). |
| `growth` | O-grid radial growth ratio; omit to solve for it from `dn`. |

### `farfield_topology`

**`circle`** — circular farfield from 4 arcs, unstructured interior sized by a
`Distance`+`Threshold` field. Isotropic: `size_min` sets a cell *size*, so the
near-wall cell is as wide as it is tall. The general-purpose path, used by the
shape dataset.

**`ogrid`** — fully structured transfinite O-grid from the wall to the
farfield. This is the **only** way to get a wall-normal spacing much finer than
the tangential one, which the isotropic field cannot express at all. The argon
cylinder needs it: `Re_c < 1` demands `dn = 9.33e-6 m` at Kn=0.002 against a
1.2e-3 m tangential spacing, a ratio of ~114. Isotropically that would need
~10⁵ points around the body.

With `ogrid`, `dn` is the fixed quantity and `growth` is **solved for** so that
the first cell height is honoured exactly and the last cell lands on the
farfield. That exactness is the point: `dn` and `n_radial` are the two dials in
M4's wall-gradient convergence study, and a requested-but-not-honoured spacing
would make the refinement sequence uninterpretable. Specifying `growth`
explicitly instead makes `dn` derived.

`n_surf` must be divisible by 4 (the ring is split into 4 transfinite sectors;
a closed ring has no 4 corners and so cannot be a single transfinite surface).
No `Recombine` is used, so each structured quad splits into 2 triangles —
required, because `gmsh2top` accepts only element types 2 and 4.

**Cell budget.** `n_surf × n_radial` quads → `×2` triangles → `×6` tets. Both
factors are forced (triangulation by `gmsh2top`'s type restriction, and 3 tets
per triangle prism because AERO-F is tet-only), so matching a 2D reference grid
of 32,768 cells means 196,608 tets.

**Limitation.** The O-grid maps wall point *i* to farfield point *i* at the same
angle — exact for a circle, increasingly skewed as the shape departs from one.
It is therefore the *cylinder* path; general Bezier shapes stay on `circle`.
Deliberately not generalised.

## `flow`

Consumed by `aerof/fluidfile.py` to generate the AERO-F input deck, **not** by
the mesher. Field names map onto AERO-F blocks confirmed against its source;
see that module's docstring for the line references.

| field | AERO-F destination |
|---|---|
| `specific_heat_ratio`, `ideal_gas_constant` | `Equations.FluidModel[0].GasModel` |
| `prandtl` | `ThermalConductivityModel { Type = ConstantPrandtl; }` |
| `sutherland_constant` | `ViscosityModel.SutherlandConstant` (μ₀ / C1) |
| `sutherland_reference_temperature` | `ViscosityModel.SutherlandReferenceTemperature` (T₀ / S) |
| `mach`, `density`, `pressure`, `alpha`, `beta` | `BoundaryConditions.Inlet` |
| `wall_temperature`, `wall_integration` | `BoundaryConditions.Wall` |
| `turbulence_closure` | `Equations.TurbulenceClosure.Type` |
| `q_inf`, `q3_inf`, `u_inf` | post-processing normalisers only |

Both Sutherland fields **must** be set: AERO-F's defaults are air's
1.458e-6 / 110.6.

A globally isothermal wall needs only the `Wall` block — no `SurfaceData`.
`DomainCore.C:704-708` remaps every adiabatic wall face to isothermal from it,
before per-surface `SurfaceData` is applied.

`wall_integration: Full` means no wall function, which is what a laminar run
wants and which also routes the wall quantities through the clean P1 tet
gradient. With `Full`, AERO-F sets `Wall.Delta = 0` itself
(`IoDataCore.C:7560`), so `Delta` need not be given.

## `solver` (optional)

Overrides `fluidfile.SOLVER_DEFAULTS` key by key. **Not decided by the
pipeline** — flux, CFL law, limiter, reconstruction and the supersonic startup
strategy are the user's to determine. The defaults carried in the generator are
Case2's, as a starting point only. AERO-F has no AUSM flux; the options are
`Roe`, `VanLeer`, `HLLE`, `HLLC`, `RotatedRiemann` (`IoDataCore.C:3313`).

## `targets` (optional)

Reference values for the section-9 comparison. `extract_surface.py` interprets
rather than diffs them — see `peak_heat_expected_aerof`.

## `partition`

| field | meaning |
|---|---|
| `nparts` | subdomains for `mpmetis` → `sower`. Without a decomposition sower produces a single subdomain regardless of `-cpu`. |

## `struct_top` (optional)

Coarse structural `.top` of the wall, written by AERO-S (`aeros -t`) from a
gmsh strip mesh, for AERO-F's `TriangleSet` inputs (e.g.
`ArtificialBoundaryLayer[i].TriangleSet.SurfaceGeometry`). TriangleSet
distances are full 3D point-to-triangle (`GeometricQuery.C:609-731`), so the
file is the wall contour **extruded across the slab**, not a flat cross-section:
a flat triangulation is only exact for fluid nodes in its own plane. See
`src/rarefied/aerof/structtop.py`.

| field | meaning |
|---|---|
| `enabled` | default `true`; `--no-struct-top` to skip. |
| `n_wall` | structural wall segments. Default `0` = **every wall node** (sagitta 0). A positive value is snapped to the nearest divisor of `n_surf` (vertices = every k-th wall node); the chord sagitta is recorded as `struct_top.sagitta`, and wall nodes between vertices see it as their wall distance. **Keep the default for `ArtificialBoundaryLayer`:** with the Hybrid/LogLinear profiles that distance gives a no-slip wall node a large initial velocity (up to 0.6 of the inlet for the argon cylinder at 64 segments), which crashed the implicit start. |
| `z_margin_factor` | extend the strip past each side plane by this fraction of the extrusion thickness (default 0, exactly the slab). |
| `ref_length` | AERO-F `ReferenceState.Length`. Default: `geometry.diameter` for circles (what `fluidfile.py` writes), else 1. If not 1, `<name>_struct_nd.top` (coordinates / length) is written as well; AERO-F reads TriangleSets unscaled, so that is the file to use. |

The leading edge is the wall node with the smallest `x·Û`, `Û` the freestream
from `flow.alpha` / `flow.beta`. The vertex selection is phased so that node is
always a structural vertex. Its coordinates go to `<name>.leading_edge.txt` and
`record.json["leading_edge"]`, for `ArtificialBoundaryLayer.X0/Y0/Z0`.
