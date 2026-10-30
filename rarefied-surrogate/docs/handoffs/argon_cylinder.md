# Handoff: Argon Cylinder — AERO-F base solve (reproduction + first surrogate case)

**Intended location:** `rarefied-surrogate/docs/handoffs/argon_cylinder.md`
**For:** a Claude Code session on the cluster, with the existing AERO-F run-setup infrastructure.
**Prepared:** 2026-09-11. Values assembled from Lofthouse, Boyd & Wright (Phys. Fluids 19, 027105, 2007) and Lo et al. (Comput. Fluids 101, 2014). Reconcile any `CONFIRM:` item before running.

---

## 1. Purpose (dual-target — read this first)

This case serves **two goals at once**, and the AERO-F setup is identical for both:

1. **Reproduction / validation.** Reproduce the Navier–Stokes CFD surface results of Lofthouse et al. (2007) for Mach-10 argon over a cylinder, to validate that our AERO-F laminar-NS base solve is set up correctly.
2. **First surrogate-pipeline base case.** Produce the base-predictor output — near-wall Maxwellian state and wall-normal gradients at the shared surface stations — that the DSMC-informed GP corrector will later sit on top of. See decisions M3, M5, M6, M10 in `docs/decisions/`.

Because AERO-F is the **base predictor** for the surrogate (decision M3), exact bit-for-bit agreement with Lofthouse is **not** the bar; a correct, consistent, converged laminar-NS solve is. See §4 for why (transport model differs from Lofthouse).

---

## 2. Locked physical parameters

### 2.1 Gas — argon (monatomic), fixed for all cases
| Quantity | Value | Note |
|---|---|---|
| gamma | 5/3 | monatomic |
| Molecular mass m | 6.633e-26 kg | 39.948 g/mol |
| Specific gas constant R | 208.13 J/(kg·K) | R = k_B/m |
| cp | 520.3 J/(kg·K) | (5/2)R |
| Prandtl number Pr | **0.67** | Eucken, monatomic |

### 2.2 Freestream — fixed for all cases
| Quantity | Value |
|---|---|
| Mach | 10 |
| Velocity U_inf | 2634.1 m/s |
| Temperature T_inf | 200 K |
| Sound speed a_inf | 263.4 m/s (check: U/a = 10.00) |

### 2.3 Per-Knudsen-number conditions
Kn is Lofthouse's freestream, hard-sphere, diameter-based definition. `p_inf = rho*R*T_inf`. `lambda = Kn*D`. `Re_D` uses the fitted Sutherland viscosity at 200 K (mu_inf = 1.331e-5 Pa·s).

| Kn_inf | rho (kg/m^3) | n (1/m^3) | p_inf (Pa) | lambda (m) | Re_D | 0.5*rho*U^2 (Pa) | 0.5*rho*U^3 (W/m^2) |
|---|---|---|---|---|---|---|---|
| 0.002 | 1.408e-4 | 2.124e21 | 5.8610 | 6.096e-4 | 8494 | 488.47 | 1.287e6 |
| 0.01  | 2.818e-5 | 4.247e20 | 1.1730 | 3.048e-3 | 1700 | 97.76  | 2.575e5 |
| 0.05  | 5.636e-6 | 8.494e19 | 0.2346 | 1.524e-2 | 340  | 19.55  | 5.150e4 |
| 0.25  | 1.127e-6 | 1.699e19 | 0.0469 | 7.620e-2 | 68   | 3.91   | 1.030e4 |

The `0.5*rho*U^2` and `0.5*rho*U^3` columns are the coefficient normalizers (§7). `lambda` is the freestream mean free path — not needed by AERO-F, but recorded because it sets the near-wall spacing target for the eventual DSMC / sub-mfp resampling on the same geometry.

### 2.4 Geometry
| Quantity | Value |
|---|---|
| Body | 2-D **planar** circular cylinder |
| Diameter D | 0.3048 m (12 in) |
| Radius | 0.1524 m |
| Extent | **Full** cylinder (not half); no symmetry plane |

**RESOLVED 2026-09-12 — moot.** The mesh uses a *circular* farfield centred on
the cylinder, so there is no off-centre placement to choose: the boundary is
1.64 D (0.4999 m) from the centre in every direction, matching the paper's
nearest-boundary distance. See §6 for why a tight circular domain is legitimate
at M=10.

### 2.5 Wall boundary condition
| Quantity | Value |
|---|---|
| Wall temperature T_wall | 500 K (isothermal, fixed) |
| Velocity BC | **no-slip** (matches Lofthouse CFD) |

Note: the a-posteriori first-order Maxwell slip (decision M3) is applied in **post-processing** for the surrogate outputs (§6.2), **not** in the solve. The CFD solve itself is no-slip, which is what makes it comparable to Lofthouse.

---

## 3. Transport model — fitted two-constant Sutherland (LOCKED)

AERO-F Sutherland form: `mu(T) = mu_0 * T^1.5 / (T + T_0)`, where in AERO-F's naming **`mu_0` is the Sutherland constant (C1)** and **`T_0` is the Sutherland reference temperature (S)**.

**Use these values:**
```
mu_0 (AERO-F) = 2.235e-6    # kg/(m·s·K^0.5)
T_0  (AERO-F) = 275         # K
Pr            = 0.67
```
Check values: mu(200 K)=1.331e-5, mu(1000 K)=5.543e-5, mu(6000 K)=1.655e-4 Pa·s.

**Provenance / why these numbers (do not silently replace them):** these constants were **fitted to the VHS power law** (omega=0.734, mu_ref=5.07e-5 at 1000 K) that Lofthouse's DSMC used and that their CFD transport was matched to — fitted over the flow's full 200–7000 K range (stagnation temperature behind the M10 shock is ~6900 K). They are **not** the room-temperature COMSOL constants (2.125e-5, 273, 114) or the second literature set (2.29e-5, 300, 135); both of those sag ~25–29% below the correct transport in the shock layer. The fitted set cuts max error over the range to ~15% (RMS ~8%) and the expected peak-heating bias from ~14% to ~6%. See §9 for the consequence.

---

## 4. Why exact reproduction is not the bar (and what to expect)

Lofthouse's CFD used argon collision-integral transport; AERO-F only supports Sutherland. Sutherland's form asymptotes to T^0.5 at high T while the true transport is ~T^0.734, so **no** Sutherland constants match perfectly in the shock layer. The fitted set (§3) is the best achievable compromise and runs **~6% low on viscosity/conductivity at post-shock temperatures**.

Consequence, by quantity:
- **Pressure / Cp / drag:** transport-insensitive → should match Lofthouse CFD tightly.
- **Peak heating:** expect AERO-F to come in **~5–6% below Lofthouse's CFD** by construction (see §9 target table). This is a documented transport-model artifact, **not** a setup error. Do not chase it as a bug.

For the **surrogate** (the real long-term use), this is fine: the corrector learns (DSMC truth − AERO-F base), so it only requires the base to be **consistent and reproducible**, which Sutherland is. Critical downstream requirement (record, act on later): **SPARTA's VHS must be set to the same argon** these constants were derived from (omega=0.734, mu_ref=5.07e-5 at 1000 K), or the corrector inherits a transport mismatch on top of the physics.

---

## 5. Numerics & solver settings

- **Steady, viscous, laminar, compressible.** No turbulence model (decision M4: Re_D is 68–8494 here, far below transition; the flow is laminar).
- **Baseline:** start from **case2** (the steady viscous simulation tutorial this session already knows) and adapt it to this geometry/conditions.
- **Convergence tuning:** Mach-10 blunt-body convergence will likely require adjusting the **upwinding parameter (beta)** and/or **dissipation parameter (gamma)** relative to the case2 defaults. Expect to iterate on these. The stagnation-line bow shock is prone to the carbuncle instability; more dissipation / more upwinding at the shock is the usual remedy — tune beta/gamma until the stagnation-region solution is clean and steady.
- **Convergence criterion:** residual drop **and** stability of the surface quantities that matter (integrated drag, stagnation heat flux) — check the surface outputs have stopped changing, not just the residual norm.

**RESOLVED 2026-09-12** (read from the AERO-F source, not inferred). The deck is
now *generated* from the case config by `src/rarefied/aerof/fluidfile.py`; see
that module's docstring for the line references.

- (a) `ViscosityModel { Type = Sutherland; SutherlandConstant = 2.235e-6;
  SutherlandReferenceTemperature = 275; }` (`IoDataCore.C:1866-1876`) —
  confirms this document's C1/S naming. **Both must be set**: the defaults are
  air's 1.458e-6 / 110.6. Prandtl:
  `ThermalConductivityModel { Type = ConstantPrandtl; Prandtl = 0.67; }`.
- (b) `Inlet { Type = External; Mach; Density; Pressure; Alpha; Beta; }`
  (`IoData.h:689-707`). Mach + density + pressure; T follows from p = rho*R*T,
  and §2.3's values are consistent at R = 208.13.
- (c) `Wall { Type = Isothermal; Temperature = 500; Integration = Full; }`
  (`IoData.h:820-821`). **No `SurfaceData` block is needed** for a uniformly
  isothermal wall: `DomainCore.C:704-708` remaps *every* adiabatic wall face
  from the global `Wall` block before per-surface data is applied. `Full` means
  no wall function, which also routes wall quantities through the clean P1 tet
  gradient. With `Full`, AERO-F sets `Wall.Delta = 0` itself
  (`IoDataCore.C:7560`), so `Delta` need not be given.
- (d) Farfield is a single `InletFixed_2` group with
  `Space.Boundaries.Type = StegerWarming` (characteristic-based). Laminar is
  `TurbulenceClosure { Type = None; }` (`IoDataCore.C:2361-2363`).

**Also found: no `.dwall` file is needed.** `IoDataCore.C:6985-6997` requires it
only for Spalart-Allmaras/DES or boundary-AMR, so `cd2tet` and the dwall
`sower -fluid -split` pass are skipped for laminar runs
(`scripts/prep_aerof_case.sh` does this automatically).

---

## 6. Mesh & near-wall requirements

- **Topology:** **RESOLVED 2026-09-12** — a fully structured transfinite
  **O-grid** from the wall to the farfield, full cylinder
  (`farfield_topology: ogrid` in the case config). Near-wall-orthogonal by
  construction, so this satisfies the requirement below either way.

  One correction to the stated rationale: orthogonality is **not** needed for
  the wall-normal gradient to be correct. AERO-F forms the full gradient tensor
  from the attached tetrahedron's P1 shape-function gradients and only then
  contracts with the face normal (`PostFcn.C:1834` heat flux, `:1256` viscous
  traction), and a P1 gradient is exact for a linear field on *any*
  non-degenerate tet. What orthogonality-with-clustering actually buys is
  **anisotropy**, i.e. resolution economy — which is what makes this case
  feasible at all. See the M4 amendment in `docs/decisions/DECISIONS.md`.
- **Near-wall spacing:** `Re_c < 1` evaluated at **wall** conditions (pressure
  from the M=10 normal-shock jump p2/p1 = 124.8 times the stagnation recovery
  p0/p2 = 1.181, density from the cold 500 K wall, mu from the fitted
  Sutherland) gives the per-case `dn` now in the configs:

  | Kn | dn [m] | dn/D | vs tangential at n_surf=256 |
  |---|---|---|---|
  | 0.002 | 9.33e-6 | 3.06e-5 | 114x |
  | 0.01 | 4.66e-5 | 1.53e-4 | 26x |
  | 0.05 | 2.33e-4 | 7.65e-4 | 5x |
  | 0.25 | 1.17e-3 | 3.82e-3 | 1x |

  Cross-check: a 128-cell radial O-grid spanning 0.3476 m gives dn between
  3.4e-5 (growth 1.05) and 4.2e-6 (growth 1.07), so the Re_c value sits in that
  band at growth 1.0624. Two independent routes agree.

  These remain **starting guesses**; M4's refinement is still to be run. `dn`
  and `n_radial` are the two dials, and `dn` is honoured *exactly* (verified
  against the mesh, not the input) so the refinement sequence is interpretable.
- **Farfield:** a **circular** boundary at 1.64 D radius (0.4999 m), matching
  the paper's nearest boundary distance of 0.5 m from centre (3.28 R) but not
  its 1.0x1.2 m box shape — a deliberate, recorded deviation. Justified because
  at M=10 the bow shock stands off only ~0.021 m (1.14 R), nothing communicates
  upstream, and the wake exits supersonically; that is precisely why the paper
  could use so small a domain.
  `CONFIRM:` still open for **Kn=0.25**, where the shock stands farther off as
  the flow rarefies. May need enlarging per case.
- **Sharp features:** none (smooth convex body) — this is the easy meshing case.

---

## 7. Coefficient definitions (match Lofthouse exactly)

```
C_P = (p - p_inf) / (0.5 * rho_inf * U_inf^2)
C_F = tau       / (0.5 * rho_inf * U_inf^2)
C_H = q         / (0.5 * rho_inf * U_inf^3)      # note U^3, not a Stanton/enthalpy form
```
- Surface angle **Phi = 0 at the front stagnation point**, 180 at the rear.
- **Total drag reported as drag per unit length (N/m).**
- **Peak heating** = q averaged over the surface within **1 degree** of the stagnation point (W/m^2).
- Use the per-case normalizers in the §2.3 table.

Units bookkeeping: Lo et al. report drag as a force in **N** (on the 0.3048 m cylinder) while Lofthouse reports **N/m**; the numeric values coincide because it's per-unit-span. Report **N/m** to match Lofthouse.

---

## 8. Required outputs

### 8.1 Reproduction outputs (validate against Lofthouse)
- Surface distributions **C_P, C_F, C_H vs Phi** (0–180; full cylinder is symmetric, so top/bottom should agree — a free internal check).
- **Total drag per unit length (N/m).**
- **Peak heating (W/m^2)**, averaged within 1 deg of stagnation.

### 8.2 Surrogate base-predictor outputs (for the pipeline — decision M6)
At the **shared surface stations** defined on the single analytic geometry (the ~30-station set; both AERO-F and the later SPARTA runs report to the same station ids):
- Base Maxwellian state at the wall: **rho, u (vector), T**.
- **Near-wall wall-normal gradients:** dT/dn and d(u_tangential)/dn (one-cell finite difference on the orthogonal near-wall mesh).
- **Local pressure and local Mach** at each station.
- **a-posteriori first-order Maxwell slip** post-processing (decision M3): slip velocity and temperature jump computed from the wall-normal gradients; report the wall Maxwellian **with** slip applied (this is the base the corrector will use). Match the accommodation coefficient to the SPARTA wall model (fully diffuse, sigma=1, unless changed).
- **Gradient-length-local Knudsen number** Kn_local = lambda_local / L_Q (decision M5), using the local mean free path from the base wall state and a local gradient length L_Q = Q/|grad Q|.

Write these in a **station-indexed** format (one record per station id) so they align one-to-one with the DSMC VDF data later.

`CONFIRM:` whether AERO-F exports the near-wall gradients directly or they must be computed in post from the field; and the exact station-set definition file to read the ~30 station locations/normals from.

---

## 9. Target numbers & validation checklist

**Lofthouse CFD targets** (what we are reproducing) and DSMC reference (what CFD is being compared to in the paper):

| Kn | Drag/len CFD (N/m) | Drag/len DSMC | Peak heat CFD (W/m^2) | Peak heat DSMC | **Expected AERO-F peak heat (~0.94×CFD)** |
|---|---|---|---|---|---|
| 0.002 | 186.5 | 187.3 | 90569 | 89792 | ~85100 |
| 0.01  | 40.2  | 40.0  | 40884 | 39319 | ~38400 |
| 0.05  | 9.46  | 8.91  | 18186 | 16067 | ~17100 |
| 0.25  | 2.64  | 2.08  | 7905  | 5984  | ~7400 |

Independent cross-check (Lo et al., Kn=0.01, DSMC): drag ~40.0 N, peak heat flux 39319 W/m^2 — consistent with the DSMC column above.

**Checklist (interpret, don't just diff):**
- [ ] **Pressure/Cp** matches Lofthouse CFD closely across Phi (transport-insensitive). This is the primary "is the setup right" check.
- [ ] **Drag/length** within ~1–2% of Lofthouse CFD at Kn=0.002 and 0.01. (Note it is the DSMC column that these should physically agree with at low Kn; Lofthouse CFD and DSMC drag agree to <1% there.)
- [ ] **Peak heating** lands near the **Expected AERO-F** column (~6% below Lofthouse CFD), **not** exactly on the CFD number — that offset is the fitted-Sutherland transport artifact (§4). If heating matches Lofthouse CFD exactly, suspect the wrong (higher-T) viscosity was used; if it is far below the expected column, suspect under-resolved near-wall spacing.
- [ ] **Full-cylinder symmetry:** top and bottom surface distributions agree (internal sanity check; asymmetry signals a mesh or convergence problem).
- [ ] **Expected divergence at high Kn is OK:** at Kn=0.05 and 0.25 the no-slip CFD is expected to diverge from DSMC (higher drag, higher heating) — this is the documented no-slip breakdown and the empirical demonstration of the base predictor's Kn ceiling (decision M3), **not** a failure.

---

## 10. Run plan / sequencing

1. **Start with Kn=0.002** (densest, most continuum → easiest convergence and cleanest CFD–DSMC agreement for validation), but **set up all four cases**.
2. Get Kn=0.002 converged and validated against §9 before proceeding, tuning beta/gamma per §5.
3. Run the wall-gradient refinement (§6) on Kn=0.002 and freeze the near-wall spacing.
4. Proceed to Kn=0.01, then 0.05, then 0.25; check farfield adequacy per case (enlarge domain for 0.25 if needed).
5. Produce §8.1 (reproduction) and §8.2 (surrogate station outputs) for each converged case.

---

## 11. I/O, registry, and constraints

- **Do not commit run outputs or large field data.** Write outputs under an ignored directory (e.g. `outputs/argon_cylinder/kn<...>/`) and register each in `data/registry.yaml` with provenance: case name, Kn, solver settings (beta/gamma, mesh id), and a note that the transport model is the fitted Sutherland (§3).
- Resolve all data/mesh/output paths **through the registry**, not hard-coded (decision E3).
- **Do not** alter the moment/reconstruction code or the decision log as part of this task; this handoff only exercises the AERO-F base stage.
- Surface any ambiguity as a `CONFIRM:` note rather than guessing (mesh placement, input syntax, station-set file, farfield BCs).

---

## 12. Open items — status as of 2026-09-12

**Resolved (see the sections above for the evidence):**
- ~~cylinder center placement~~ — moot; circular farfield centred on the body (§2.4).
- ~~AERO-F input syntax~~ — all four parts read from source; the deck is now
  generated by `aerof/fluidfile.py` (§5).
- ~~the station definition file~~ — stations are indices into the wall curve
  (`geo.stations`), so every station id is an exact mesh node. Recorded in each
  run's `.record.json` under `stations`.
- ~~whether AERO-F exports near-wall gradients directly~~ — **it does not**, and
  neither does it export distributed wall shear: `SkinFrictionCoefficient`
  hardcodes the x-tangent (`PostFcn.C:1246`) and `Force` is integrated only.
  `aerof/surface.py` reconstructs the P1 tet gradient in post — the same
  operator AERO-F uses internally — and is verified against analytic linear and
  pure-shear fields in `tests/test_surface_reconstruction.py`.

**Still open:**
- `CONFIRM:` **solver settings** — beta/gamma, flux, CFL law, limiter, and the
  supersonic startup strategy. **User-owned.** First attempt with Case2-derived
  defaults failed at iteration 0 with negative pressure in the near-wall cells
  around the whole circumference (worst at Phi = 1.4 deg) — the classic
  impulsive-start problem §5 anticipates. `scripts/run_aerof_variant.sh` makes
  sweeps cheap (mesh and sower output are shared by symlink).
- `CONFIRM:` **near-wall first-cell height** — `dn` per case is a Re_c<1
  starting guess; M4's wall-gradient refinement has not been run.
- `CONFIRM:` **domain adequacy for Kn=0.25** — the shock stands farther off as
  the flow rarefies.
- `CONFIRM:` **SPARTA-side VHS** matching argon (omega=0.734,
  mu_ref=5.07e-5 @1000 K) before any surrogate training uses this base —
  record now, act on at the DSMC stage.
