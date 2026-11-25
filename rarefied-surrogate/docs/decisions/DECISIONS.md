# Decision Log — DSMC-Informed GP Surrogate (rarefied-surrogate)

**Intended location:** `rarefied-surrogate/docs/decisions/README.md`
**Last updated:** 2026-10-29 (section D: amendments and new decisions from the argon-cylinder validation)
**Status of this file:** draft, assembled from design conversation — reconcile each entry against the actual code/config before trusting it.

---

## How to use this log

Each entry records one locked (or proposed) decision: the **context** that forced it, the **decision** itself, and its **consequences** — plus, where relevant, what it **supersedes** or which alternatives were **rejected** and why. Recording the rejected paths is deliberate: it stops us (and any Claude Code session) from re-litigating settled questions.

This is a single-file log for now because the repo is mid-reorganization. When it stabilizes, each entry can be promoted to its own numbered ADR file (`0001-repo-layout.md`, …) with no rewriting.

**Status legend:**
- **Accepted** — decided and in force.
- **Proposed** — leaning this way, but gated on a diagnostic or not yet committed.
- **Superseded** — replaced by a later entry (noted inline).

**Scope tags:** `[eng]` engineering/repository · `[model]` method/physics.

---

# A. Engineering / repository decisions

## E1 — `rarefied-surrogate` is a self-contained, extractable subtree of `DSMC-GPR` `[eng]`
**Status:** Accepted

**Context.** `DSMC-GPR` currently holds both this surrogate project and the separate direct DSMC–FEM coupling project. They share a *domain* (rarefied, DSMC, FST) but the actually-shared *code* is narrow (SPARTA setup, geometry/mesh generation, argon properties, some I/O). A repository is the unit of context for a Claude Code session; a two-project repo taxes every session.

**Decision.** Keep both projects physically in `DSMC-GPR` for now, but develop the surrogate work as a self-contained subtree (`rarefied-surrogate/`) with its own `README.md`, `PIPELINE.md`, `src/` package namespace, and tests — structured **as if it will be extracted**. Organize `src/` **by pipeline stage** (geometry → sampling → sparta → moments → reconstruct), not by file type, so the layout mirrors the data flow.

**Consequences.** Focused context for Claude Code today (point a session at the subtree, declare the sibling project out of scope) without paying the split cost. Splitting later is a `git filter-repo` + directory move, not a disentangling project.

**Split trigger (watch for any of these):** a Claude Code session edits the wrong project; incompatible dependency versions between the two; the SciTech artifact needs a clean standalone repo; the work is made public. On the first trigger, extract — and factor the genuinely shared code into a small `dsmc-common` package rather than duplicating it.

---

## E2 — Notebooks are an interface; `src/` holds the implementation `[eng]`
**Status:** Accepted

**Context.** Most existing work lives in Jupyter notebooks, which gave fast iteration but strand load-bearing logic (moment math, shape/region generation, reconstruction) in a form that is hard to reuse, test, diff, or hand to Claude Code.

**Decision.** **If a line of code defines behavior, it belongs in `src/rarefied/`; if it inspects behavior, it belongs in a notebook.** Notebooks import from the package and look at results; they do not define pipeline logic. Two notebook classes: `notebooks/exploratory/` (unpoliced scratchpad, not part of the pipeline) and `notebooks/validation/` (thin, reproducible, e.g. the corrupted-Maxwellian figures). A **promotion path** governs migration: develop freely in an exploratory notebook, and when a piece of logic earns its keep (will be called again by a stage, a test, or future-you), promote it into `src/`, replace the cell with an import, and add a test if it is load-bearing. Do **not** over-promote genuine one-offs.

**Consequences.** Fast loop preserved via `%autoreload 2` (edit `src/`, re-run cell, see change with no restart). Use `jupytext` on **validation** notebooks only, so they diff cleanly and Claude Code can read/edit the paired `.py`; exploratory notebooks stay unpaired to avoid friction.

---

## E3 — Data stays out of git; a registry points to it `[eng]`
**Status:** Accepted

**Context.** VDF/distribution data (including existing local pickles) is large and lives authoritatively on the cluster, where the compute is. Local and cluster must stay in sync via git, which is for small versioned code/config.

**Decision.** Commit code and config; **do not** commit data. Maintain `data/registry.yaml` as a manifest mapping dataset name → absolute path, format, and provenance (which case/run/config produced it). All code resolves data paths **through the registry**, never hard-coded. Treat the existing pickles as **precious archived inputs**: register them with provenance and read them through a single documented loader in `src/rarefied/io/`.

**Consequences.** One place answers "where is dataset X"; a cluster session can resolve paths a local session cannot. Registry is the natural future hook for DVC/git-annex if reproducibility guarantees are later needed — not adopted now (a documented manifest is ~90% of the benefit).

**Later hardening (optional):** migrate the archival format from pickle to a language-agnostic, self-describing format (HDF5 / NPZ with a documented schema) to escape pickle's version-coupling. Deferred.

---

## E4 — A regression test guards the known-good results before any refactor `[eng]`
**Status:** Accepted (to be created)

**Context.** The hand-derived moment functions and reconstruction are validated crown jewels; the danger in reorganizing is silently breaking them while moving them.

**Decision.** Freeze one trusted case (a specific Kn, its computed moments, its final dimensional fluxes) from the corrupted-Maxwellian experiment as expected values, and write an end-to-end regression test that runs the pipeline on the archived pickle and checks it still reproduces them. Write this **immediately after the mechanical relocation and before any refactoring**.

**Consequences.** Once green in the new structure, relocation is proven non-destructive, and every later change (including edits by a Claude Code session on the cluster) is guarded. This is what makes it safe to let a remote session modify the moment/reconstruction code.

---

# B. Method / modeling decisions

## M1 — Single-Maxwellian base representation `[model]`
**Status:** Accepted

**Context.** The VDF is represented as a base Maxwellian times a Hermite correction series; the corrector learns the correction coefficients.

**Decision.** The base is a **single** Maxwellian, defined by one density, one bulk velocity, one temperature. This is a deliberate architectural choice, **not a simplification**: it maps exactly onto what any continuum solver (Euler/NS) produces at the wall, so the corrector can sit on top of a cheap base the host simulation already computes.

**Rejected alternative — multi-Maxwellian / Mott-Smith (two-stream) base.** Although a bimodal base better matches near-free-molecular VDFs, it carries extra parameters (split fraction, two drift/temperature pairs) that **no continuum solver produces**, so the base would have to be *learned* rather than *read from the solver* — ill-posed in exactly the way this architecture avoids. The single Maxwellian's inability to represent bimodality is what the correction terms are for (see M2).

---

## M2 — Surface fluxes are exact orthogonal projections onto low-order Hermite coefficients `[model]`
**Status:** Accepted — **load-bearing**

**Context.** Reviewers will invoke Grad/Hermite convergence limits (e.g. Cai–Torrilhon: the series about a single Maxwellian diverges once tail temperature exceeds ~2× the base). Our high-Kn cases plausibly violate that.

**Decision.** We do **not** reconstruct the pointwise VDF; we compute a finite set of low-order velocity moments (stress = 2nd, heat flux = 3rd). Because the Hermite basis is orthogonal against the Maxwellian weight, each such moment is an **exact linear functional of the low-order coefficients**, insensitive to truncation error or divergence of the full series (which live entirely in the functional's kernel). Coefficients are obtained by **orthogonal projection** (direct moments of the sample), **not** by nonlinear least-squares fitting of the pointwise VDF — projection is what guarantees the low-order coefficients equal the empirical low-order moments.

**Consequences.** Series divergence and negative/non-realizable truncated `f` are irrelevant to the delivered fluxes, provided we never evaluate `f` pointwise (we don't, for the FST use case). This is the one-line reviewer rebuttal. It also means the implementation must keep using projection, never a curve-fit, or the guarantee is lost.

---

## M3 — Base predictor: laminar no-slip AERO-F + a-posteriori first-order Maxwell slip, sampled at the wall `[model]`
**Status:** Accepted — supersedes earlier base-predictor framings — **amended 2026-10-21: bounded slip/jump (section D)**

**Context.** AERO-F has no built-in slip model and no easy Robin-BC path, and we will not implement one now. No-slip *read at the wall* is degenerate (u=0, T=T_wall → stationary Maxwellian carrying zero convective flux).

**Decision.** Run **laminar no-slip** NS in AERO-F to convergence, then apply **first-order Maxwell slip-velocity and temperature-jump** algebra as a **post-processing step** from the converged near-wall gradients, and read the base Maxwellian **at the wall** (now non-degenerate). Match the accommodation coefficient to SPARTA's wall model.

**Supersedes:** (a) NS-with-slip via Robin BC — no easy AERO-F path; (b) reading the base at the boundary-layer edge / a fixed off-wall offset — the a-posteriori slip removes the need for an arbitrary reference.

**Consequences.** Known consistent bias (no-slip over-stiffens the wall gradient → slip slightly high, growing with Kn) is smooth and absorbed by the corrector. The corrector's usable Kn ceiling is now **empirical**, set by the Week-1 base-smoothness diagnostic; above it, hand over to the freestream-married corrector (M8). AERO-F doubles as the fluid side of the eventual coupling.

**Second-order slip:** rejected for now (no agreed coefficients; needs a noisier 2nd normal derivative; benefit only above Kn~0.5 where the base is dubious anyway). Journal-scope at most.

**Corroborated 2026-09-12 — the premise is stronger than stated.** This entry's context says "AERO-F has no built-in slip model." The source in fact contains a *partially implemented but entirely dead* Maxwell slip model, which supports the a-posteriori decision rather than undermining it. Do not be misled into thinking the built-in path is usable:

- `Face::computeMaxwellSlipTerm` (`Face.C:806-809`) is an **empty stub**, and it is the only possible caller of `Elem::computeMaxwellSlipTerm`.
- `SubDomain::computeMaxwellSlipTerm` (`SubDomain.C:2315`) has **no callers anywhere** in the tree.
- `MaxwellSlipData::zeroconstant` **defaults to 0.0** and multiplies *both* terms in `MaxwellSlipFcn::compute` (`SlipFcn.h:35`), so the kernel returns zero slip velocity even if reached.
- There is **no temperature jump** at all (no `TemperatureJump`/`Smoluchowski` anywhere). First-order Maxwell slip needs both; velocity slip alone over-predicts wall heat flux.
- The intended integration point is the ROM hyperreduction path (`sampleFaces`, assignment rather than accumulation), not the standard residual assembly.
- It exists only in `aero-f-2`, not `aero-f` or `aero-f-lite`.

Making it work would be a solver project — implement the face hook, wire it into residual assembly over all wall faces, set `ZeroConstant`, and add the missing temperature jump — not a configuration change. M3's post-processing route remains the correct call.

---

## M4 — Laminar (no turbulence model); wall-gradient convergence study replaces y+; no solution-adaptive refinement `[model]`
**Status:** Accepted — **mesh-topology clause amended 2026-09-12** (see *Amendment* at the end of this entry)

**Context.** Reynolds number across 90–120 km is ~10^3 at the dense-end worst case (checked: 90 km, L=10 m, M=20 gives Re ~1.5e4; typical meter-scale ~200) versus transition ~5e5–1e6. Rarefaction forces low Re.

**Decision.** Use **laminar** compressible NS — no RANS, no LES. Because turbulence is absent, the **y+ apparatus does not apply**; instead a **wall-gradient convergence study** (refine near-wall spacing until wall heat flux and shear stop changing) sets and freezes the spacing, since the wall-normal gradients are the consumed product. Use a fixed **graded unstructured (gmsh) mesh topology** on convex bodies, with a **scale-relative sizing rule** so the discretization bias is consistent across the geometry sweep, and stagnation-region resolution; far-field distance keyed to the shock-standoff correlation. **No solution-adaptive mesh refinement.** *(Amended 2026-09-12 — was "hyperbolic-extrusion … with a carbuncle-resistant flux (AUSM-type)". See the Amendment note below.)*

**Rejected — RANS/LES:** would inject spurious eddy viscosity into a flow with none, corrupting the near-wall gradients. **Rejected — adaptive refinement:** makes discretization error (hence base bias) a solution-dependent function per case, breaking the base-consistency the corrector marriage depends on. Consistency across the geometry sweep beats peak per-case shock sharpness.

**Consequences.** The residual meshing difficulty concentrates at the leading-edge/stagnation station (shortest gradient length) — run the W1 wall-gradient study at the bluntest, highest-Mach case. Sharp-edged geometries (flat panel) get a hand-checked mesh, not the automated pipeline.

---

### Amendment (2026-09-12): mesh topology and flux

Two clauses of the decision above were written before the AERO-F source and option set had been read. Both are corrected here rather than silently overridden; the laminar, no-adaptive-refinement, and wall-gradient-study clauses are **unchanged and still in force**.

**1. Hyperbolic extrusion → graded unstructured gmsh.**

The original rationale for hyperbolic extrusion was to guarantee clean wall-normal gradients by making mesh lines orthogonal to the wall. That turns out to be unnecessary, because **AERO-F never uses mesh orthogonality to form them.** For each boundary face it builds the *full* gradient tensor from the attached tetrahedron's P1 shape-function gradients and only then contracts with the face normal:

- heat flux — `PostFcnNS::computeHeatPower`, `PostFcn.C:1834`: `computeTemperatureGradient(dp1dxj, T, dTdxj)` → `computeHeatFluxVector(kappa, dTdxj, qj)` → `q·n`
- viscous traction — `computeViscousForce`, `PostFcn.C:1256`: `computeVelocityGradient(dp1dxj, u, dudxj)` → `computeStressTensor` → `tij·n`

The P1 gradient is exact for a linear field on any non-degenerate tet, so element orthogonality never enters the consumed product. What *does* set the error is near-wall **spacing** — which is precisely what M4's wall-gradient convergence study already governs.

The replacement serves M4's real intent (consistent discretization bias across the sweep, so the corrector's base stays consistent) by a different mechanism: every mesh length is expressed as a fraction of the shape's characteristic diameter `D`, making the sizing rule scale-invariant. See `config/schema.md`.

Practical consequence: this removes the pyHyp toolchain (CGNS + PETSc + cgnsutilities, none of which are available as Sherlock modules) from the critical path entirely.

**2. AUSM-type flux → not used, and not available.**

AERO-F offers only `Roe`, `VanLeer`, `HLLE`, `HLLC`, `RotatedRiemann` (`IoDataCore.C:3313-3315`). There is no AUSM option, so the original clause was unimplementable as written.

**We are not using an AUSM flux.** AERO-F handles shock waves and discontinuities perfectly well with its available schemes; the earlier clause reflected a concern about blunt-body carbuncles that is better addressed through solver configuration than through a flux the code does not have.

**Selecting the solver settings** — flux, CFL law, limiter, reconstruction, and the startup strategy for supersonic cases — is a separate task, owned by the user and informed by the AERO-F tutorials. It is deliberately **not** a pipeline concern and is not decided here. The mesh pipeline is agnostic to all of it.

**3. One further gap this exposed, recorded not decided.** Stage [4c] needs *tangential* wall derivatives as well as normal ones, and AERO-F exposes neither a gradient tensor nor a tangential derivative: the `VectorType` enum (`PostFcn.h:40-43`) offers only `D2WALLGRAD`, and `TEMPERATURENORMALDERIVATIVE = 33` (`PostFcn.h:32`) is a dead enum slot with no input keyword and no computation behind it. So stage [4c] must reconstruct the P1 tet gradient itself in post-processing — bit-for-bit the same operator quoted above. See `PIPELINE.md` Contract D.

---

## M5 — Feature vector: geometry + freestream + ARD-pruned base-solver locals `[model]`
**Status:** Accepted

**Context.** Pure local geometry is a complete point description at high Kn (free-molecular locality) but incomplete at moderate Kn, where non-local/collisional history matters.

**Decision.** Keep the **local geometric block** (local angle of attack, angle about centroid, surface normal, curvature) and the **global freestream block** (global Kn, Mach/speed, altitude, wall temperature). **Add base-solver-derived local features**, led by the **gradient-length-local Knudsen number** `Kn_local = lambda_local / L_Q` (local mean free path from the base wall state over a local gradient length `L_Q = Q/|grad Q|`) — the natural coordinate for how much correction a point needs — plus near-wall `dT/dn` and `du_t/dn` (already computed for slip) and local pressure/Mach.

**Admissibility rule (hard):** a feature is allowed **iff** it is computable from (geometry + freestream + base solve) without running DSMC. Anything derived from the DSMC/true VDF is an **output** and is forbidden as an input (target leakage).

**Consequences.** Nondimensionalize features so ARD lengthscales are comparable and transfer across scale; let **ARD prune** redundancy (Kn_local, local pressure, dT/dn are correlated — keep the most physical, drop the rest). Note the two-level data structure: one run yields ~30 *correlated* local points at one freestream, so effective sample size tracks the number of **distinct runs**, not rows.

---

## M6 — DSMC↔CFD registration via shared surface stations; wall-normal-thin sampling; statistics by time-averaging `[model]`
**Status:** Accepted — **amended 2026-10-21: DSMC-defined λ-scaled thickness, per-node deployment (section D)**

**Context.** AERO-F (body-fitted, nodal) and SPARTA (region-sampled) have different surface discretizations, so pairing the DSMC VDF with the AERO-F base state is not naturally one-to-one. The earlier SPARTA sampling used a union of small isotropic circles.

**Decision.** Neither grid is master. Generate both the AERO-F surface and the SPARTA surface elements from a **single analytic geometry**, and define a shared set of **surface stations** (~30, indexed by arc-length / angle-about-centroid, each with location + normal) on that analytic surface. Both codes report to the station id → pairing is one-to-one by construction; the station set is also where the feature vector lives, and (at deployment) the station→FEM transfer reuses the AERO-suite matcher. For the DSMC sampling itself, use a **wall-normal-thin, tangentially-elongated** region at a **frozen normal offset**, and buy statistics by **time-averaging the steady ensemble** and particle weighting — **not** by enlarging the region.

**Rejected — isotropic / enlarged sampling regions:** they average over ~a mean free path in the wall-normal direction, smearing the incident/reflected bimodality and the gradients we need.

**Consequences.** Size the region against `L_Q` (stagnation station is the worst case). Freeze the offset via a **heat-flux-monitored offset/size sensitivity study** (heat flux is the tail-sensitive moment that degrades first; low-order moments won't warn you) — this belongs in the Week-1 pipeline freeze.

---

## M7 — Two-level design of experiments: LHS seed + active learning on GP variance `[model]`
**Status:** Accepted

**Context.** Expanding the feature space makes sampling design matter; each expensive DSMC run yields ~30 local points for free but only **one** global (geometry × freestream) condition.

**Decision.** Design at two levels. **Global level** (which geometry × freestream to run — where the DSMC budget lives): seed with a space-filling **Latin hypercube**, then **active learning** — place subsequent runs where the GP posterior variance is highest. **Local level** (surface stations): comes free from discretizing each body.

**Rejected — full-factorial / even-partition grid:** dies in the ~6–10-D global space.

**Consequences.** Same variance signal drives per-geometry fine-tuning (M8). Acquisition targets *global* conditions; take the local sweep for free.

---

## M8 — Learning architecture: two regime correctors; foundation model + per-geometry exact-GP residual `[model]`
**Status:** Accepted (abstract-scope small; scaled version journal-scope)

**Context.** No single base spans the full Kn range, and we want a model that trains on general geometries yet sharpens on a specific one.

**Decision.** **Two correctors by regime:** a no-slip-married corrector (continuum → transition, up to the empirical ceiling from M3) and a freestream-married corrector (free-molecular, base = analytic freestream Maxwellian). **Transfer via the same recursion as the method:** a **foundation model** `F(x)` trained on pooled multi-geometry data with a scalable backbone (**SVGP** with inducing points, or a small NN), then **per-geometry fine-tuning** by fitting an **exact residual GP** `G(x)` to `r = a - F(x)` on a small active-learning-selected target set, deployed as `a_hat = rho*F(x) + G(x)` (Kennedy–O'Hagan autoregressive form; warm-start G's lengthscales from F). The exact residual GP restores calibrated uncertainty on the specific object.

**Scope.** Abstract: demonstrate the mechanism on a handful of geometries with a held-out target (zero-shot vs few-shot vs from-scratch). Journal: the scaled random-geometry foundation model.

**Note on naive vs sparse GP:** an exact GP is O(N^3) and caps ~1e4 points; SVGP funnels the data through M << N inducing points for ~O(N·M^2), hence the split (SVGP foundation for scale, exact GP for the small residual with UQ).

---

## M9 — Declared scope is quasi-steady `[model]`
**Status:** Accepted

**Context.** The surrogate returns a steady flux for the instantaneous surface state; this is only valid when the fluid relaxes far faster than the structure moves or heats.

**Decision.** State the **quasi-steady assumption** explicitly as the method's declared domain of applicability: time-scale separation `tau_fluid << tau_structure`, equivalently reduced frequency `k = omega*L/U << 1`. Put this up front in the paper.

**Consequences.** Turns "we don't do unsteady problems" from an apparent limitation into a scoped modeling choice. It is the criterion that admits M10's aeroheating case and excludes panel flutter.

---

## M10 — Validation case & geometry: quasi-steady conjugate aeroheating on a convex body `[model]`
**Status:** Accepted — supersedes panel flutter as the primary case

**Context.** The primary validation must live inside the quasi-steady domain (M9) and on a geometry the surrogate is trained for.

**Decision.** Primary validation/demonstration = **quasi-steady conjugate aeroheating on a convex (reentry-capsule-like) body**: the fluid relaxes in microseconds while the wall heats over seconds–minutes, and it maps onto the published DSMC–FEM conjugate benchmark (external reference). The **geometry** is a distribution of convex-ish shapes for the foundation set plus a **held-out capsule-like body** that doubles as the generality target (M8) and the aeroheating-demo geometry. Standing validation ladder: MMS verification → a-priori static moments → one-way steady conjugate (external ref) → quasi-steady march stability/consistency audit → analytic high-Kn flux check → (stretch) one minimal coupled reference run + speedup.

**Superseded / deferred.** **Panel flutter demoted** to a journal boundary-of-validity study — flutter's physics *is* the unsteady aerodynamic phase lag (reduced frequency not small), which a quasi-steady surrogate structurally cannot represent; a flat panel is also geometrically out-of-distribution with near-singular edges. **Micrometeoroid entry** deferred to a journal regime-spanning showcase.

---

## M11 — Density handling `[model]`
**Status:** **Proposed** — gated on the Week-1 near-wall-density diagnostic — **direction accepted 2026-10-28: coefficients must reproduce fluxes with the CFD density (section D)**

**Context.** The normalized VDF integrates to 1, so dimensional fluxes scale linearly with the externally supplied density `n` (equivalently the zeroth Hermite coefficient `a_0`). Flux error inherits density error one-to-one — true of any method, not a defect, but it depends on how well the base predicts near-wall density.

**Decision (tentative).** Default to taking `a_0`/density **externally from the base solver** (keeps the normalized shape corrections O(1) and interpretable). **If** the W1 diagnostic shows the base's near-wall density error is not smooth/small at the target Kn, add a **learned `a_0` correction** — a density correction on top of the base density, using the same GP machinery as the higher moments — rather than folding scale into the shape regression.

**Consequences.** Decision finalizes after the W1 measurement. Keep scale (`a_0`) and shape (`a_{k>=1}`) corrections separable either way, to preserve the interpretable decomposition.

---

## M12 — Mesh generation is gmsh-driven; the pipeline is cluster-only from stage [4a] `[eng]`
**Status:** Accepted (2026-09-12)

**Context.** M4's amended mesh clause needs a concrete tool. Two constraints decided it. First, `gmsh2top` — the only route from a mesh to an AERO-F `.top` — accepts **only** element types 2 (triangle) and 4 (tetrahedron), and cannot read MSH 4.1 (its version-4 branch was written against 4.0). Second, Sherlock's `gmsh/4.10.1` module forces `gcc/10.1.0`, which breaks the py312 numeric stack the rest of the package runs on, and the pip `gmsh` wheel cannot load at all because `libGLU.so.1` is absent cluster-wide.

**Decision.** Generate a `.geo` from the curve and invoke the **gmsh CLI as a subprocess** in its own module environment (`src/rarefied/aerof/gmsh_env.sh`); never import gmsh into the Python process. Always write **MSH 2.2**, and never use `Recombine`, so extruding a triangulated surface yields tetrahedra.

**Consequences.** The `.geo` is a human-inspectable artifact that mirrors the group's working `NACA0012.geo`, which is a side benefit rather than a cost. It also fixes the capability boundary: stages from [4a] onward need `gmsh`, `gmsh2top`, `mpmetis`, `sower`, `cd2tet`, `aerof2` — all group-installed in `/home/groups/cfarhat/bin`, with **no local equivalent**. The pure-Python layer (`geometry/curves`, `aerof/mshio`, `aerof/quality`) deliberately imports none of them and runs anywhere, so curve generation, mesh-quality metrics, and the eventual Contract D reconstruction stay locally testable. Documented, not enforced in code.

---

## M13 — Surface stations are ordered clockwise, anchored on the +x ray `[model]`
**Status:** Accepted (2026-09-12)

**Context.** M6 makes shared surface stations the DSMC↔CFD registration layer, pairing the two solvers by station id. That only works if both sides agree on the ordering. They did not: the SPARTA-side generator `geometry/circle.py:51` emits points **clockwise** (`np.linspace(0, -2*np.pi, …)`), while the new AERO-F-side curve module was written **counter-clockwise**. An orientation mismatch reverses station ids everywhere except index 0 — and on a symmetric test shape it would look fine in aggregate while being wrong point-by-point.

**Decision.** **Clockwise, project-wide.** Station 0 is anchored where the **+x ray from the area centroid** crosses the surface, proceeding clockwise.

The constraint ordering made this nearly forced:

| side | requirement | source |
|---|---|---|
| SPARTA | **clockwise, hard** | external requirement on surface node definition |
| AERO-S / existing coupling | **clockwise** | `notebooks/mesh_pipeline/mesh_export.py:76`, `np.argsort(-angles)` |
| AERO-F | **indifferent** | repairs orientation itself, see below |

AERO-F is orientation-agnostic, demonstrated rather than assumed: `GeoSource.C:340` calls `Elem::checkVolume` (`ElemCore.C:150-160`), which swaps nodes 1↔2 on any negative-volume tet at load time, and the reference circle run reported `changed the orientation of 11004 boundary faces` (of 21152) while still producing correct physics (stagnation at the nose, M≈0.87 over the shoulders, Cd≈0.19, `Lz/|F| = 2e-6`).

One side has a hard requirement, one already complies, the third is free. Clockwise also **invalidates nothing**: `circle.py`, the archived `KN_eq_*` pickles, and `tests/characterization/geometry_reference.npz` are all untouched.

**Consequences.**
- `signed_area()` is **negative** for a valid curve; callers wanting magnitude must use `abs()`.
- `aerof/geo.py` reverses to counter-clockwise internally for gmsh's `Plane Surface`. That is private and non-load-bearing (AERO-F repairs face orientation anyway); station indices are always defined on the clockwise input.
- The +x-ray anchor is required for station ids to be **reproducible across shapes** — without it, index 0 falls wherever the input curve happened to start, which for a Bezier shape is arbitrary.
- Shapes whose +x ray crosses the surface more than once have an **ambiguous** origin and are **rejected** by `curves.validate`. This is consistent with M10's convex-body scope and drops into the batch driver's existing reject/retry loop. Note a single closed loop always has an odd crossing count, so the failure mode is 3+, not 0 — and a shape that is star-convex about its centroid always has exactly 1.

**Rejected alternative — standardize on counter-clockwise** (the mathematical convention, and what positive shoelace area implies): impossible, because SPARTA's requirement is external and non-negotiable, and flipping the SPARTA side would invalidate the archived pickles this project's own characterization reference depends on.

**Rejected alternative — keep both conventions with an index-mapping helper** (`i → (n-i) % n`): preserves existing data but leaves two live conventions in a codebase whose whole premise is that station ids pair one-to-one. The mapping would be correct exactly until someone forgot to call it.

---

# C. Related open items (not yet decisions)

These are pending confirmations, tracked here so they aren't lost — resolve into decisions as they settle:

- **AERO-F argon transport model** for the argon-cylinder reproduction: match Lofthouse's collision-integral viscosity via a power-law with omega = 0.734 anchored to the VHS reference, plus Prandtl = 2/3 (Eucken, monatomic) — *to derive/confirm*.
- **Domain extent / far-field placement** rule vs. existing AERO-F setup infrastructure — *to confirm*.
- **Which Kn cases to run** (all four vs. focus), symmetry (half vs. full cylinder), 2-D planar confirmation — *to confirm*.
- **Argon constants** (molecular mass, gamma = 5/3) stated but to be confirmed against the papers.
- **Per-geometry surrogates over a flight envelope** (recorded 2026-11-12): a possible direction after the current
  workflow and publication, not a change of plan. It extends M8's per-geometry arm.
  See `docs/future/per_geometry_surrogates.md`.

---

# D. Amendments and new decisions (2026-10-21 → 2026-10-29)

These come from the M10 argon-cylinder validation (Kn 0.01–10). Evidence:
`docs/handoffs/aerof_base_drain_convergence.md` (§10) and `docs/handoffs/data_generation_readiness.md`.

### M3 — amendment (2026-10-21): bounded slip and jump
The linear first-order slip/jump extrapolation diverged in rarefied wakes (T_jump of 1e7–1e13 K).
- **Decision:** use the **bounded** form. u_slip = u_t of the CFD solution at the slip length ξ = λ; T_jump =
  T_CFD at ζ = 2γ/(γ+1)·λ/Pr, minus T_w. The probe distance is capped at 0.25 D.
- **Base Maxwellian:** T = T_w + T_jump, u_t = u_slip, n = p_w/(k T).
- **Read point:** the wall node.

### M6 — amendment (2026-10-21): DSMC-defined, λ-scaled thin stations; same regions on both solvers; per-node deployment
The "frozen normal offset" is replaced by a **DSMC-defined thickness**:
- δ = max(min(c·λ_wall, cap·L), floor), with λ_wall the near-wall DSMC mean free path.
- Thin set (`stage3_00_thin`): c = 0.25, cap = 0.01 L.

Further decisions:
- **Thickness from DSMC, not CFD**, because CFD becomes unreliable at high Kn and stations are a training-time
  construct.
- **Same geometric regions on both solvers:** the AERO-F wall *is* the SPARTA polyline, and CFD data are extracted
  inside the same DSMC-defined stations.
- **Deployment:** the model is evaluated at **every fluid-mesh wall node**, from that node's local geometry and its
  slip-corrected CFD Maxwellian. Every input must therefore be computable at a single wall node (M5).
- **Gradients:** post-processed after the solve (P1 reconstruction).

### M11 — resolution of direction (2026-10-28): the coefficients must reproduce fluxes with the CFD density
**Status:** Accepted. Targets implemented 2026-10-29 in `moments/targets.py`:
- **Stored per station:** `rho_dsmc`, `rho_cfd`, `density_ratio` = ρ_dsmc/ρ_cfd and `log_density_ratio`.
- **Shape coefficients:** `coef`, `coef_in`, `coef_out`.
- **Density-absolute coefficients:** `coef_abs`, `coef_in_abs`, `coef_out_abs`, each = ratio × shape.
- **Moments:**
  - `moments` are evaluated from (ρ_cfd, a), i.e. the contract;
  - `moments_shape_only` use (ρ_cfd, c), i.e. what is lost without the density term (windward Cp ×1.3–2.1 at Kn 1).
- **Training table:** carries `log_density_ratio` and the `*_abs_*` columns.
- **Still open:** the flux-loss training itself, which belongs to the model stage.
- **Finding:** n_dsmc/n_cfd is 0.94–1.02 windward at Kn 0.01–0.1, but 0.12–0.76 windward and 18 – 5e5 on the lee
  side at Kn ≥ 1.
- **Decision:** the deployed model never sees n_dsmc, so the learned coefficients plus n_cfd must reproduce the
  fluxes. Store density-absolute coefficients a = (n_dsmc/n_cfd)·c (for B, per half ×w_h).
- **Learning form:** factored, log(n_dsmc/n_cfd) plus O(1) shape coefficients, keeping scale and shape separable as
  originally intended. Train with a flux loss computed with n_cfd.
- **Open:** whether to replace the drained NS lee-side base density with a free-molecular/ballistic blend gated by
  a breakdown indicator.

### M14 — AERO-F base-solution recipe (2026-10-28) `[model]`
**Status:** Accepted.
- **Step 1** (unchanged run24): ABL initial condition, first order, CflMax 25, Eps 1e-6, MaxIts 500.
- **Step 2:** run24 numerics (Linear/Venkatakrishnan with frozen limiter, RotatedRiemann 3 × HLLE with precompute,
  Exact Jacobian, `FailSafe = AlwaysOn`), with **`CflMax = 100`, `Eps = 1e-7`, `MaxIts = 4000`**. Eps is relative to
  **step 1's initial residual**, because the restart keeps that reference.
- **Folded into** `src/rarefied/aerof/templates/FluidFileABL2.tmpl` on 2026-10-29.
- **Rejected:**
  - CflMax 1000: limit-cycles at Kn 0.1 and bursts at the farfield at Kn 1.
  - CflMax 10: stable but 2.2–2.6× slower to 1e-7.
  - Mach ramp: the user rejected it as a fallback.
  - Every second-order scheme knob tried (limiter refresh, live upwind directions, β, gradient type, reference
    direction, `FailSafe = On`, density floors, a refined base mesh): none of them change the base drain.
- **Consequences:**
  - The near-vacuum lee-side NS base is the converged second-order NS answer at Kn ≥ 0.1. It is a physics
    limitation of no-slip NS, not a numerical failure.
  - The drag is converged.

### M15 — Two target modalities in parallel (2026-10-21) `[model]`
**Status:** Accepted.
- **(A) Full-range single Maxwellian:** keeps the original plan.
- **(B) Half-Maxwellian:** incoming half about the CFD Maxwellian, outgoing half about the wall Maxwellian (T_w,
  Γ_out = Γ_in).
- **Evidence:** at K = 4, B reproduces windward Cp, Cf and Ch within 0.3–4.7% of peak at every Kn up to 10. A misses
  Cf by 28–39% at Kn ≥ 1, because shear is a half-range moment.

### M16 — z-planes of the one-layer mesh are `SlipFixed`; never `Symmetry` (2026-10-27) `[eng]`
**Status:** Accepted.
- **Why:** sower maps the `.top` name `Symmetry` to code 6, which AERO-F treats as `BC_POROUS_WALL_FIXED`. No sower
  name yields `BC_SYMMETRY` (11) (`/home/groups/cfarhat/Codes/sower/FluidDomain.C:63`).
- **Consequence:** `prep_argon_aerof.py --symmetry-planes` carries a warning and must not be used for production.

### M17 — Convergence criterion for CFD base solutions (2026-10-28) `[model]`
**Status:** Accepted.
- **Criterion:** a clean (non-fail-safe) relative residual ≤ 1e-7 against step 1's initial residual, **and** drag
  steady to ≤ 1e-5 relative over the last 50–100 iterations.
- **Why both:** the residual is density-weighted and blind to the near-vacuum base, so it isn't enough on its own.
- **Machine precision is not required.** The 1e-10 continuation is reachable but changes no wall quantity.

### M18 — Air is the priority gas; mixture VDFs are mass-weighted; energy flux is translational (2026-10-29) `[model]`
**Status:** Accepted.
- **Context:** the target application is realistic high-Mach, high-altitude flight. The validation so far was argon only.
- **Decision 1, gas:** the dataset is **N₂/O₂ air** (0.79/0.21, non-reacting; SPARTA VSS, rotational exchange on,
  vibration off).
- **Decision 2, mixture VDF:** each particle contributes to the station histogram **weighted by its mass**.
  - **Implementation:** record one histogram per species (the existing `fix ave/histo_stations` mixture filter, one
    single-species mixture each) and combine them mass-weighted in post-processing. Per-species information is kept.
  - **Moments:** use the mass density ρ (and the mean molecular mass) in place of m·n.
- **Decision 3, energy:** wall energy flux and Ch are **translational only**. Rotational and vibrational
  contributions are neglected at these low densities, and the DSMC reference is compared on the same basis.
  - **Revised 2026-10-30 (readiness L21):** decision 3 is withdrawn.
  - **Why:** on v08, rotation carries about 35% of the wall energy flux (SPARTA surface etot − ke =
    0.53 × ke). NS at γ 1.4 conducts translational + rotational energy.
  - **New definition: Ch = total = translational + rotational.** The translational part is the Hermite (B)
    incoming half with the diffuse closure. The rotational part is q_rot = E_rot,in − Γ_in k T_w, from new
    per-station rotational moments.
  - **Learned rotational scalar:** T_rot,in (flux-weighted), relative to T_cfd.
  - **Refined 2026-10-31 (`docs/handoffs/rotational_target_handoff.md`):**
    - **The learned target is θ_r = (T_rot,in − T_cfd)/T_cfd.** T_rot,in = ⟨e_rot⟩_in/k, flux-weighted over
      incoming particles, number-weighted (not mass-weighted), summed over species.
    - **q_rot and Ch are never learned directly.** At deployment q_rot = Γ_in k (T_cfd(1+θ_r) − T_w), with
      the model's own Γ_in (Hermite B), via `reconstruct.flux.q_rot_from_theta`; q_w = q_trans + q_rot.
    - **Not to be used:** station or cell rotational temperatures, which mix in wall-emitted molecules.
    - **v08 test** (`docs/handoffs/rotational_target_results.md`): deployed q_rot vs surface erot 1.7% of
      peak |Ch_total|; total q_w vs etot 3.6%; T_rot,in station vs wall-impact 1.2%; θ_r −0.17 to −0.13
      windward.
    - **Scope:** rotation only (vibration, CLL walls and base-solver changes are out of scope).
  - **Recorded data:** `fix ave/histo_stations ... erot NE EMAX` writes flux-weighted moments and a 1D erot
    histogram per half; output format version 2.
  - **v08 check:** q_rot matches SPARTA surface erot to 4.8% of peak (windward-integrated 1.031). Total Ch
    from Hermite B K≥4 + q_rot is within 3.6% of etot. T_rot,in/T_cfd is 0.83–0.87 windward and about 0.5
    in the base.
  - **Distribution shape:** incoming erot is a mixture (⟨e²⟩/⟨e⟩² = 2.16–2.32; an exponential gives 2).
    It is irrelevant for a diffuse wall, but it matters if partial or CLL accommodation is introduced.
  - **Still off:** vibration (`vibrate no`). Theory discussion: `docs/handoffs/internal_energy_handoff.md`.
- **Consequences:**
  - **Generalize:** targets, slip/jump (air γ, Pr, VSS mean free path) and `aerof/stations.py`; all of these are
    argon-specific today.
  - **AERO-F:** needs an air gas model consistent with SPARTA's VSS air.
  - **Density contract (M11):** applies in mass density, i.e. ρ_dsmc/ρ_cfd.
- **Implementation (2026-10-29):**
  - **Stage 3:** `sparta/stage3.hist_commands` writes, for a multi-species gas, one filter mixture `hs_<sp>`
    and one fix `HS_<sp>` per species. Output is `hist_<sp>.<step>.bin`; `stations.json` lists the files and
    masses in `hist_species`. Argon still writes the single `hist.*` file. Memory scales with the number of
    species (M20).
  - **Combine:** `moments/mixture.Stations`:
    - f_ρ = Σ m_s W_s / Σ m_s ΣW_s, with ρ = Σ m_s n_s and m_mix = ρ/n;
    - checks that the species grids and station lists agree;
    - tested in `tests/test_mixture.py`.
  - **Targets:**
    - the reference is σ² = kT_cfd/m_ref, where m_ref is the CFD gas mean mass (`flow/gas.py`); the
      mass-weighted mix of species Maxwellians at one T has variance kT/m_mix;
    - fluxes are mass-based;
    - `Gin` means (incoming mass flux)/m_ref; `Min` is stored as well.
  - **CFD slip/jump:** `aerof/stations.py` takes the gas from `flow.gas`. For air, λ is SPARTA's own definition
    (Bird eq. 4.77 with the VSS pairs of `air.vss`, freestream composition). It is 2–8% above the earlier Bird
    effective-VHS estimate. γ, Pr and Sutherland still come from the case's `flow` dict.
  - **Argon regression:** targets match the 10-28 files to ≤2e-15; the surface check is unchanged
    (massrho/(m·nrho) = 1 ± 7e-6).

### M19 — Air validation set before the campaign (2026-10-29) `[model]`
**Status:** Accepted.
- **Cases:** 10 cases on 10 different shapes (all 8 families plus 2 extra), plus an **11th reference air cylinder**
  at Mach 10, T_w 500 K, Kn 1, which isolates gas effects against the argon validation.
- **Conditions:** a 10-point space-filling (Latin hypercube) draw over the campaign ranges (log-Kn 0.01–5, Mach 5–10,
  T_w 500–2500 K, 80–120 km), adjusted so the extremes are covered: lowest and highest Kn, Mach 5 with T_w 2500 K,
  and a sharp body at +15°.
- **Pipeline:** the full pipeline (DSMC stages with thin stations and mass-weighted histograms; AERO-F recipe;
  targets; figures).
- **Acceptance per case:** M17 convergence; DSMC drift/pitot/Kn_cell; histogram edge weight < ~0.1%; stations
  valid; Hermite (B) windward errors within a few % of peak.
- **Drawn 2026-10-30** with `scripts/sample_validation.py` (`campaign.validation_set`, seed 20261030) into
  `config/campaigns/air_validation_v1/manifest.csv`:
  - **Shapes:** all 8 families, with fourier_blob and ellipse twice.
  - **Sharp body:** the diamond_sharp whose stored rotation is +15°.
  - **Cylinder:** at 105.8 km, where λ∞ = 0.3048 m, giving L = D and Kn 1.
  - **Cost:** the DSMC cost columns are upper bounds (loose: about 10× the argon actuals at Kn 1). Stage-2 sizing
    from stage 1 is the real per-case estimate.

  | case | role | Kn | Mach | alt km | T_w K | rot deg | L m | farfield L | AERO-F ranks |
  |---|---|---|---|---|---|---|---|---|---|
  | v00_c_blob_4 |  | 0.442 | 8.27 | 118 | 1231 | 110 | 5.11 | 12 | 216 |
  | v01_fourier_blob_9 | Kn max | 5 | 9.41 | 103 | 1805 | 232 | 0.0367 | 40 | 216 |
  | v02_superellipse_19 |  | 0.0217 | 9.51 | 99 | 881 | 153 | 3.9 | 1.64 | 48 |
  | v03_biconvex_12 |  | 0.106 | 7.62 | 83 | 1312 | 8 | 0.0507 | 2.88 | 72 |
  | v04_ellipse_5 | Kn min | 0.01 | 7.32 | 116 | 1621 | 114 | 171 | 1.64 | 48 |
  | v05_diamond_3 |  | 0.212 | 8.8 | 86 | 2291 | -5 | 0.0399 | 5.75 | 144 |
  | v06_naca4_12 |  | 1.54 | 6.99 | 89 | 914 | 13 | 0.00943 | 25 | 216 |
  | v07_ellipse_1 |  | 0.98 | 6.5 | 111 | 2302 | 268 | 0.774 | 25 | 216 |
  | v08_fourier_blob_4 | Mach min, T_wall max | 0.0628 | 5 | 93 | 2500 | 197 | 0.49 | 1.7 | 48 |
  | v09_diamond_sharp_3 | sharp +15 deg | 0.24 | 5.81 | 105 | 663 | 15 | 1.13 | 6.5 | 144 |
  | v10_circle | reference air cylinder | 1 | 10 | 106 | 500 | 0 | 0.305 | 25 | 216 |

### M20 — One fixed velocity-histogram grid for the whole campaign (2026-10-29) `[eng]`
**Status:** Accepted. Resolves readiness L7.
- **Grid:** stage-3 histograms use **±8000 m/s with 160 bins per axis** (100 m/s bins) in the station frame
  (t, n, z), plus edge bins, for every case. The range is not sized per case.
- **Why fixed:** every station shares one velocity grid, so histograms, Hermite projections and post-processing
  need no per-case grid metadata, and cases can be compared or pooled directly.
- **Why ±8000:** the air worst case is U∞ ≈ 3800 m/s at Mach 10 with T∞ 359 K, and stagnation T ≈ 7500 K
  (σ_N2 ≈ 1500 m/s); U∞ + 2.7 σ and 0 ± 5 σ both fit. 100 m/s keeps the argon (±5000/100) resolution.
- **Cost:** `fix ave/histo_stations` holds a dense copy per rank: stations × 162³ × 12 B, about 3.1 GB per rank
  with 2 species and about 73 GB per 24-core node (nodes have 191 GB). This is RAM during sampling only. Output
  stays sparse, about 30–60 MB per case. Check the memory on the first validation case.
- **Gate:** the weight in edge bins must stay below 1e-3 per station. `rarefied.moments.targets.check_edges`
  raises above `EDGE_MAX`; the fraction is stored per row as `edge_fraction`.
- **Legacy data:** argon data from before 2026-10-29 used ±5000 m/s with 100 bins. The reader takes the grid from
  the file header, so that data still reads correctly. Worst edge weight on it: 2.5e-7 (Kn 0.1).
- **Code:** `rarefied.sparta.stage3.HIST`; `rarefied.io.histo_stations.edge_fraction`.

### M21 — AERO-F cases from SPARTA cases: air gas model, per-case Sutherland, continuous sizing rules (2026-10-29) `[model]`
**Status:** Accepted, pending the validation set. Resolves readiness L3 and L4.
- **Builder:** `rarefied.aerof.case_builder` with the CLI `scripts/build_aerof_case.py`.
  - **Inputs:** any SPARTA case directory, using the wall from its `.surf` and the row from `case.json` or the
    manifest. `--sparta-stub` writes the SPARTA case from a manifest row first.
  - **Outputs:** the mesh, then partitions and sower, the recipe decks (M14), SlipFixed z-planes (M16),
    `run_aerof.sbatch` (cfarhat, whole nodes) and `postpro.sh`.
  - **Wall match:** the mesh wall must equal the SPARTA wall to 1e-9 L.
- **Gas:** a perfect gas with the DSMC gas's γ and R = k/m_mean. For air that is γ 1.4 and R 288.3; for argon,
  5/3 and 208.2. Prandtl is 0.72 for air (Eucken gives 0.737) and 0.67 for argon.
- **Viscosity:**
  - **Why Sutherland:** AERO-F has no power law (only Constant, Sutherland, Prandtl μ∝T, Herschel–Bulkley).
  - **Target:** the DSMC gas's viscosity. For air, N2/O2 VSS first Chapman–Enskog μ from `air.vss`, mixed by
    Wilke (+2.4% vs Bird's μ_ref).
  - **Fit:** a two-constant Sutherland fitted **per case** over [0.9 T∞, 1.05 T₀]. It minimizes the max
    relative error, with errors below T_wall weighted ½ because the wall layer sets τ_w and q_w.
  - **Typical errors:** 2–9% from wall to stagnation and ≤ 18% on the cold freestream side. A single fit over
    150–8000 K would be off by 17%; the argon validation fit was off by −14% to +9%.
  - **Recorded:** the fit and its errors go in `case.json` (`sutherland_fit`).
- **Sizing:** Kn = λ∞/L, with L the largest extent. The rules are fitted to the argon runs that converged.
  - **Farfield radius:** max(1.64, min(27.1 Kn, 25), 8 Kn) L. It reproduces 1.64 / 2.5 / 25 / 36.9 / 73.9 L at
    Kn 0.01 / 0.1 / 1 / 5 / 10 and is monotone.
  - **Far-field cell size:** max(0.05, Kn/20, farfield/160) L.
  - **Partitions:** 24 × ceil(nodes / 100k), from 24 to 240.
  - **dn:** `blmesh.first_cell_for(L, Re_L)`.
- **Open:** the rules are validated only on the Mach 10 cylinder. The validation set (M19) checks them on sharp
  shapes, at Mach 5 and across T_w.

### M22 — Curvature-limited stations, fixed sampling count, AERO-F Eps 1e-8 (2026-11-03) `[eng]`
- **Stations:** delta = min(lambda rule, 0.2/kappa) (readiness L24/L27). The station Cp error is controlled by
  delta*kappa; the limit cut it from 13-17% to 3.6-5.6% on rounded noses. Sharp vertices (turn > 30 deg) are
  not limited; they keep their corner stations.
- **Sampling:** a fixed 300k stage-3 steps for every case. Time comes first; a target sample count per
  station is deferred. At 300k the curvature-limited stations are noise-dominated (Cf / Ch up to ~10%), and
  that noise halves at 1M.
- **Gates:** Cp over all non-corner windward stations; Cf / q_rot / q_total over the lambda-rule stations,
  with the curvature-limited ones reported only.
- **AERO-F:** step 2 stops at Eps 1e-8 (was 1e-7); this removes the drag drift (L26).

### M23 — Curvature-limited cases sample up to 2M steps; batch-means noise variances (2026-11-04) `[eng]`
- **Sampling:** steps = max(min(300k, budget over all stations), min(2M, budget over the curvature-limited
  stations)). Cp on rounded noses passes at 2M (v05 2.86%, v06 2.45%) and fails at 300k; this supersedes the
  fixed-300k part of M22.
- **Noise:** stage 3 samples in 10 consecutive blocks. Their sum is the target histogram (exact); their spread
  gives per-target noise variances (`targets_noise.json`) for a fixed-noise GP. Training without noise
  ignores the file.
- **Campaign:** 194 cases (6 excluded for unusable surfaces).

### M24 — Campaign v2: Kn 0.05–5, 250 cases (2026-11-04) `[model]`
- **Range:** log-uniform Kn 0.05–5 (was 0.01–5). Mach 5–10, 80–120 km and T_w 500–2500 K are unchanged.
- **Size:** 265 drawn (seed 20261104); unusable geometries and the surplus are excluded, leaving 250
  (`config/campaigns/air_m5-10_80-120km_kn0.05-5_tw500-2500/`).
- **Why:**
  - The corrector targets transition and higher-Kn flow.
  - Below about 0.05, NS errors are mostly no-slip Cf, which slip NS can address.
  - DSMC there is prohibitively expensive and biased by near-wall resolution (readiness L30).
- **Recipe:** unchanged from M22/M23. Gates from readiness L29. Run as `$SCRATCH/air_campaign_v2`.

### Open items in section C: status
- **Argon transport:** resolved. A two-constant Sutherland fit (2.235e-6, 275 K) to SPARTA's VHS
  (ω = 0.734, μ_ref = 5.07e-5 Pa s at 1000 K) with Pr = 0.67.
- **Far-field placement:** partly resolved, for the cylinder: max(table[Kn]·D, 8 λ∞). A continuous rule for
  arbitrary Kn and shapes is still open.
- **Kn set:** validation is now Kn 0.01, 0.1, 1, 5, 10 (plus a 0.25 benchmark), full cylinder, 2D one-layer.
- **Argon constants:** m = 6.63e-26 kg (SPARTA `ar.species`), γ = 5/3, R = 208.24 J/kg/K.

---

*End of log. Promote entries to individual numbered ADR files once the reorganization settles.*
