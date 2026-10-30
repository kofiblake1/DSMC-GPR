# AERO-F second-order convergence failure at Kn ≥ 0.1: the cylinder base region drains

> **Read first (2026-10-29):** the problem in the title is resolved. The final recipe (step 2 CflMax 100, Eps 1e-7)
> converges at Kn 0.1–10, to 1e-10 if continued (§10.6). §2–§9 are the investigation history: statements there
> such as "never converges", CflMax 1000 and Eps 1e-18 as the recipe, and test N's "strong symmetry" are superseded.
> The consolidated status is `docs/handoffs/data_generation_readiness.md`.


Status as of 2026-10-27. Written to hand off to other sessions: what fails, what has been measured, which
hypotheses have been ruled out, and what is still open.

**If you are an agent on Sherlock:** read `/etc/agents/AGENTS.md` first (Rule 12). Heavy work only inside a Slurm
allocation; login nodes (`*-ln*`) are for light editing and inspection only.

---

## 1. Context and goal

- **Project:** a DSMC-informed corrector. It learns Hermite coefficients on top of a CFD (AERO-F, NS) base
  Maxwellian, to reproduce the DSMC wall moments Cp, Cf and Ch cheaply. DSMC is SPARTA. The CFD base state is
  extracted at wall nodes and inside DSMC-defined stations (see `PIPELINE.md` [4c], `src/rarefied/aerof/stations.py`).
- **Validation case:** Mach 10 argon cylinder, D = 0.3048 m, Kn = 0.01, 0.1, 1, 5, 10.
- **What the user wants:** converged **second-order** AERO-F solutions at all Kn, including a resolved
  low-density base region behind the body. Low base density at high Kn is expected physics; it should be
  challenging, not impossible. The user regards the limiter (Venkatakrishnan) as fixed.

## 2. Case setup (Kn 1, the test case for everything below)

| Item | Value |
|---|---|
| Freestream | argon, n∞ = 4.247e18 m⁻³, ρ∞ = 2.816e-7 kg/m³, T∞ = 200 K, U∞ = 2634.1 m/s, M = 10, p∞ = 0.01173 Pa |
| Rarefaction | λ∞ ≈ 0.28–0.30 m (≈ 1 D), Re_D ≈ 14.5 |
| Wall | isothermal no-slip, T_w = 500 K (`StickMoving_1`) |
| Transport | Sutherland 2.235e-6 / 275 K (fitted to SPARTA VHS), constant Pr = 0.67, γ = 5/3, R = 208.24 J/kg/K |
| Mesh | 2D one-layer extrusion (z thickness 0.05 D); circular farfield at 25 D; 565,570 nodes; first cell dn = 9.09e-5 m; wall = the SPARTA 300-point polyline; size cap 0.15 D. Cell size h ≈ 0.011 D next to the base and windward wall, 0.021 D at r = 1–2 D, 0.035 D at 2–5 D in the wake. |
| Boundaries | `InletFixed_2` (one circular farfield, Steger–Warming), `SlipFixed_3` (the z planes) |
| Mode | `Problem { Type = Steady; Mode = Dimensional; }`, ReferenceState Length 0.3048 |
| Parallel | 240 MPI ranks (240-part decomposition), aerof2 = `/home/groups/cfarhat/bin/aerof2`, built from `/home/groups/cfarhat/Codes/aero-f-2` |

**Two-step ABL recipe** (templates in `src/rarefied/aerof/templates/FluidFileABL{1,2}.tmpl`; originally hand-tuned
on a continuum case, `$SCRATCH/rs_argon_run24/simulations/argon_cylinder_kn0p002`; the template header naming an
`argon_m10_kn1` case is stale):
- **Step 1:** ArtificialBoundaryLayer initial condition, `Reconstruction = Constant`, Approximate Jacobian,
  Hybrid CflLaw (Cfl0 1, CflMax 25, floor Cfl1 0.5), `FailSafe = On`, Eps 1e-6, MaxIts 500.
- **Step 2:** restart from step 1. `Reconstruction = Linear`, Venkatakrishnan limiter (Eps 0.1),
  `PreComputeLimiter = On`, least-squares gradients, Beta = 0.5, Gamma = 1.
  - Flux: RotatedRiemann (NFluxes 3, all HLLE, `UpwindingDirection = VelocityDifference`,
    `PreCompute = On`, `ReferenceDirection = CustomDirection (0,0,1)`).
  - Solver: Exact Jacobian, Backward Euler, Newton MaxIts 1, GMRES(200) with RAS, `FailSafe = AlwaysOn`.
  - CFL and stopping: Hybrid CflLaw (Cfl0 1, CflMax 1000 in the template, capped to 100 and then 10 in our runs),
    **Eps = 1e-18**, so it always runs to MaxIts (2000, global iteration count).

## 3. The symptom

- **What we observed first:** step 2 never converges at Kn ≥ 0.1. The residual shows repeated spikes to a fixed
  value of ≈ 8.67e-5.
  - At CFL 100 there were also bursts of negative-pressure clipping at the outer boundary, with shocks visibly
    reflecting from the downstream farfield.
  - The final output step looked unphysical while the one before looked fine.
  - **CFL 10 removed the outer-boundary bursts; the non-convergence stayed.**
- **What it actually is:**
  1. **The spikes are a print artefact.** Every 8.67e-5 value is printed on an iteration where AERO-F logs
     "Activating failsafe…". Between them the residual falls steadily, e.g. 1.5e-4 at iteration 400 to 1e-7 at
     1900 (Kn 1, CFL 10).
  2. **The fail-safes come from the base region:** nodes whose linear reconstruction gives negative density or
     pressure, at r ≈ 0.6–5 D within ±30° of the downstream axis.
  3. **Everything except the base is converged.** Windward side, shock layer and far field change by less than
     1e-4 per 50 iterations, the 5-significant-digit precision of the xpost output. Drag is constant to about 1e-5
     (0.0176183 N over the span; CFL 100 and CFL 10 agree).
  4. **The base region drains monotonically toward vacuum.** Base region: r < 2 D, |φ| < 45° from the +x
     downstream axis.

| Kn 1, CFL ≤ 10 baseline | Value |
|---|---|
| End of step 1 (first order) | base min ρ ≈ 1.6e-2 ρ∞ |
| Step 2, iteration 2000 | base min ρ = 6e-8 ρ∞, about 10,000 nodes below 1e-3 ρ∞, still falling ~0.08 decades per 50 iterations (sign flips in only 12% of intervals) |
| DSMC (SPARTA, same case) | base min n ≈ 2.7e-3 n∞; on the axis 0.018 n∞ (x = 0.5 D) up to 0.35 n∞ (x = 1.5 D) |

Kn dependence (step 2, same recipe):

| Kn | Base in step 2 | Fail-safes | End state |
|---|---|---|---|
| 0.01 | stays filled (min 0.3 ρ∞) | 17 | converged, residual 7.7e-13 |
| 0.1 | drains to 4.5e-6 ρ∞, then partly refills (7e-4) | 45 | not converged (3.3e-7 at 2000) |
| 1 | drains monotonically to 6e-8 ρ∞ | 754 | not converged |

**Flow in the drained base (Kn 1):**
- **No recirculation.** Every density band has outward radial velocity (+220 to +620 m/s). DSMC has no
  recirculation either: only 3 of 1115 base cells have u < 0.
- **Accelerating into rising pressure.** Along the axis the gas accelerates from 0 at the wall to Mach 1 at
  x = D, while the pressure *rises* from 1e-6 p∞ to 0.9 p∞ at 5 D. That is viscous-stress driven, not
  pressure driven.
- **Viscous stress vastly exceeds pressure.**
  - Median (max) |τ|/p in the base: 0.2 (1.2) at Kn 0.01; 4 (2,000) at Kn 0.1; 340 (6×10⁷) at Kn 1.
  - Kinetic theory keeps |τ| of order p or less; NS has no such bound.
- **Out-of-plane noise.** There is a spurious zero-mean z-velocity, std 16 m/s at r = 0.6–1 D and 0.3 m/s far away
  (~2% of local speed), in this one-layer "2D" mesh. Probably unrelated.

**Pseudo-time, not iterations, governs the drain.** CFL 100 reaches the same drained state in fewer iterations
than CFL 10. All comparisons below use **accumulated CFL** (the sum of CFL over step-2 iterations) as the clock.
The baseline reaches about 6,000 by iteration 1000 at CFL 10.

## 4. What the AERO-F source says (aero-f-2)

- **Frozen limiter.** With `PreComputeLimiter = On`, the limiter φ is computed once, when its stored values are
  all zero (`Domain.C:370`), i.e. on the first step-2 evaluation. It is saved to `references/DEFAULT.LIM` and
  reread on restart.
  - It is refreshed only if `residual < PreComputeLimiterEps × initial residual`, every `PreComputeLimiterFreq`
    iterations (`TsDesc.C:1386`).
  - The template leaves `PreComputeLimiterEps` at its default of 0, so it is **never refreshed**.
  - The limiter's Jacobian contribution is zeroed when frozen (`DistNodalGrad.C:814`).
- **Fail-safe resets globally.** Each activation sets the failing nodes to first order, and also **zeroes the
  precomputed rotated-Riemann upwind directions everywhere** (`Domain.C`, fail-safe branch of
  `computeFiniteVolumeTerm`).
- **Reconstruction formula** (`RecFcn.h:143`): `V_ij = V_i + (0.5 − β)(V_j − V_i) + β·∇V_i·(x_j − x_i)`
  (`Edge.C:774`).
  - Equivalently, β = (1 − κ)/2 in the MUSCL κ-family. β = 1/3 is κ = 1/3; β = 0.5 is Fromm; β = 1 is fully
    upwind (κ = −1). Larger β means more upwinding and more dissipation.
- **Reference direction is near-irrelevant here.** With 3 fluxes, `n0` is the upwind direction,
  `n2 = ref × n0`, `n1 = n0 × n2` (`FluxFcnDesc.C:119`). With all three fluxes HLLE, changing the reference
  direction only permutes n1 and n2, except where n0 ∥ ref (fallback to 2 fluxes).
- **`SlipModel = Maxwell` (wall BC) is dead code.**
  - Nothing at the Domain, SpaceOperator or TsDesc level calls `SubDomain::computeMaxwellSlipTerm`.
  - The slip coefficients in `SlipFcn.h` are multiplied by `ZeroConstant`, which defaults to 0.
  - It has no temperature jump anyway.
  - A slip wall would need source changes and a rebuild.
- **Knobs found but not yet used:** sphere, box and cone **Fixes** (force first order in a region, permanently
  or on fail-safe), `SecondLimiter`, `XiU`/`XiC` (edge-based gradient terms), `LeastSquares MinCount`,
  `UpwindingDirection = VelocityAverage | TriangleSet`, RotatedRiemann `Jacobian` option, and the CFL-law
  parameters.

## 5. Experiments (all Kn 1; `$SCRATCH/argon_cylinder_m10_aerof/kn1_test*`)

Each test runs a fresh step 1 (identical every time, ending at iteration 356 with residual 9.9885e-7), then step 2.
Rounds 2 and 3 change one line from test A.

| Test | Step-2 change | Base min ρ/ρ∞ near ~6,000 accumulated CFL | Nodes < 1e-3 ρ∞ | Fail-safes | Verdict |
|---|---|---|---|---|---|
| Baseline (`kn1`) | run24 deck, CflMax 10 | 3.9e-5 (iteration 1000); 6e-8 by iteration 2000 | 5,421 → ~10,000 | 754 (2000 iterations) | drains |
| A `kn1_testA_limrefresh` | `PreComputeLimiterEps = 1`, `PreComputeLimiterFreq = 50` (limiter refreshed every 50 iterations) | 1.5e-5 | 6,495 | 43 | drains; frozen limiter **not** the cause |
| B `kn1_testB_limrefresh_rrOff` | A + RotatedRiemann `PreCompute = Off` (live upwind directions) | 1.5e-5 at ~5,600 | 5,381 | 3 + 0 + 15 | drains; live directions **not** the fix |
| D `kn1_testD_beta0p75` | A + Beta = 0.75 | 2.7e-5 | 5,535 | 28 | drains |
| D `kn1_testD_beta1o3` | A + Beta = 1/3 | 1.3e-5 | 6,707 | 95 | drains |
| D `kn1_testD_beta0p25` | A + Beta = 0.25 | 7.1e-6 | 6,272 | 156 | drains |
| E `kn1_testE_wls` | A + `LeastSquares { Type = Weighted; }` | 1.7e-5 | 6,056 | 26 | drains |
| F `kn1_testF_galerkin` | A + `Gradient = Galerkin` | 6.7e-6 | 5,725 | 39 | drains |
| G `kn1_testG_refdirInlet` | A + `ReferenceDirection = InletVelocity` | 1.4e-5 | 6,500 | 40 | identical to A |
| **C `kn1_testC_step1long`** | **first order (step 1) run to iteration 1900** | **1.62e-2 → 1.68e-2, steady** | 0 | 0 | **holds a DSMC-like base** |

Notes on the table:
- **B's history.** B ran in three pieces: iterations 357–1000; a continuation from 1000 that the CFL law
  parked at 0.4–1, stopped at 1313; and a rerun from iteration 1300 with the CFL floor raised (`Cfl0 = Cfl1 = 5`)
  to iteration 2000.
  - Live directions cost about 2.7–3.3 s per iteration, against about 1 s.
  - They also make the CFL law back off, probably because the Exact Jacobian no longer matches the residual.
  - At matched accumulated CFL, B sat on the baseline drain track throughout.
- **β affects robustness, not the drain.** Fail-safes fall steadily as β rises (156 / 95 / 43 / 28 for
  β = 0.25 / 1/3 / 0.5 / 0.75). The drain changes only marginally.
- **Test C caveat.** The Hybrid CFL law parks step 1 at the 0.5 floor from about iteration 330, which is also
  why step 1 always stops at 356. The last 1,500 iterations of C therefore add only about 750 units of
  accumulated CFL.
  - The stronger evidence is that C had accumulated about 7,400 units by iteration 350 at CFL 25 (more than the
    baseline step 2's ~6,000), with the base still filled.
- **Output indexing.** `results/Density.bin` holds step 1's outputs (iterations 0–350, every 50) before step 2's.
  Output 0 is the ABL initial condition (0.4 ρ∞), not the end of step 1.

## 6. What is ruled out, and the working hypothesis

**Ruled out** as the cause of the drain:
- frozen limiter;
- frozen rotated-Riemann directions, and the global direction reset on fail-safe;
- β (0.25–0.75);
- gradient method (ordinary or weighted least squares, Galerkin);
- rotated-Riemann reference direction;
- CFL cap (10 vs 100: same track in pseudo-time);
- farfield boundary (the base drain is local to r < 2–5 D);
- Exact Jacobian (it only changes the path, not the steady state).

**Working hypothesis (unconfirmed).** Step 1's filled base is sustained by first-order upwinding's
**numerical density diffusion**.
- At second order that diffusion is mostly gone, and nothing in NS replaces it: a single-species NS gas has no
  physical mass diffusion.
- Meanwhile the no-slip wall and the outer shear layers drive viscous stresses up to 10⁷ times the local
  pressure, which drag the base gas downstream faster than it is resupplied.
- So the second-order NS steady state on this mesh may genuinely be a near-vacuum base. Its approach to that
  state is slow, and limited by positivity.
- DSMC fills the base through molecular (kinetic) transport that NS lacks.

**Competing possibilities not yet excluded:**
- the drain is a discretization or resolution artefact of second order in the strong expansion behind the
  body (mesh-dependent);
- the true second-order steady state has a finite base density, and the pseudo-time path just doesn't reach it;
- it is something shared by both steps that only shows when dissipation is low: the HLLE flux, the wall BC
  implementation, Steger–Warming farfield, or the one-layer 3D extrusion with slip z-planes and spurious vz.

## 7. Open directions (not yet tried)

1. **Mesh-dependence check (next planned).** Run first order and second order on a mesh refined in the base,
   r < 3 D and |φ| < 60°, at roughly half the current cell size.
   - If the first-order base density falls with refinement, its fill is numerical and the hypothesis stands.
   - If the second-order drain changes with h, it is a resolution artefact.
   - Needs a refinement box added to the mesher (`src/rarefied/aerof/geo.py`, `pipeline.run_case`) and a new
     mesh and decomposition.
2. **Longer second-order runs to an asymptote.** Does the drain level off anywhere? The baseline was still
   falling at 6e-8 at iteration 2000. Kn 0.1 drained and then partly refilled, so the dynamics are slow and
   non-monotone.
3. **Positivity-preserving second-order options in AERO-F.** Second order everywhere with a Fixes region in the
   base was judged undesirable, since the user prioritises second order. Other ideas:
   - reconstruction in different variables (not exposed in the input, as far as we found);
   - `SecondLimiter` (counts as changing the limiter);
   - `XiU`/`XiC`, `UpwindingDirection = VelocityAverage`;
   - the RotatedRiemann `Jacobian` option.
4. **Physics changes.**
   - Wire up a working Maxwell slip and temperature-jump wall in AERO-F (source change).
   - Bounded-stress or regularized constitutive models (Grad-13/R13, Burnett-type, or a stress limiter |τ| ≲ p).
   - A floor or regularization on viscosity at very low density.
   - Any of these changes the CFD base state the corrector is trained on; the current convention is no-slip NS
     plus slip and jump corrections applied afterwards, see `docs/handoffs/argon_cylinder_cfd.md` and
     `PIPELINE.md`.
5. **Problem setup.** A true 2D solver path, if AERO-F has one, instead of the one-layer extrusion. A
   farfield/outflow treatment downstream (split inflow and outflow arcs).
6. **Practical fallback for the data pipeline.** Use converged windward and shoulder states, and flag or mask
   lee-side stations at Kn ≥ 0.1. The user prefers to avoid this.

## 8. Other cases

- **Kn 0.01:** converged, drag 39.64 N/m.
- **Kn 0.1:** step 2 not converged; the base drained and partly refilled.
- **Kn 5 (37 D domain, 553k nodes)** and **Kn 10 (74 D, 590k nodes):** not yet run with the current recipe.
  - The CFL-10 Kn 5 rerun died at step-1 iteration 308 from an MPI daemon loss when the agent session ended,
    not numerically.
  - Kn 10 step 1 failed at startup: negative-pressure errors, CFL halved to 0.06, at nodes with
    |vz| ≈ |vx| near the body.
  - Older CFL-1000 runs of both are partial (`kn5_bigdomain_cfl1000`, `kn10_bigdomain_cfl1000`).

## 9. Practical notes

- **Paths:**
  - cases: `$SCRATCH/argon_cylinder_m10_aerof/<kn>`, test cases `kn1_test*`;
  - DSMC: `$SCRATCH/argon_cylinder_m10/<kn>` (grid dumps in `out/stage3_00/grid.*.dump`; columns
    id xc yc nrho | T p u v nrho massrho | λ τ Kn).
- **Scripts:**
  - `scripts/prep_argon_aerof.py` builds the cases;
  - `scripts/aerof_base_density.py <Density.xpost> <.top> --n-inf N` prints the base-density history per
    output step;
  - `scripts/render_aerof_fields.py <root> <sim> --step k` renders fields;
  - runners `run_kn1_tests.sh` and `run_kn1_tests2.sh`, logs `run_kn1_tests_{A,BC}.log` and
    `run_kn1_tests2.log`.
- **Post-processing:** merge one field with
  `sower -fluid -merge -con data/fluidmodel.con -mesh data/fluidmodel.msh -result results/Density.bin -output postpro/Density -name Density`
  (modules `devel math viz`, `gcc/9.1.0 netcdf/4.4.1.1`).
- **Accumulated CFL from a log:**
  `grep -E "^It " log_step2.out | awk '{i=$2+0; s+=$8+0} i%100==0 {printf "%d:%.0f ", i, s}'`.
- **Copying a case:** copy `data/`, `sources/`, the `argon_m10_kn1/` mesh directory (step 1 needs
  `argon_m10_kn1/argon_m10_kn1_struct_nd.top` for the ABL IC), `case.json`, both decks, and `run_steps.sh` with
  the root path edited. AERO-F overwrites `results/` and `references/`.
- **Restarts.** Step 2 reads `references/Solution.bin` and `Restart.data`, which are overwritten every 50
  iterations. Back them up before continuing a run. MaxIts counts global iterations from the restart.
- **Launching:** `mpirun -np 240` from the allocation's own `srun` shell.
  - A shell reached by `ssh` into the job node has no Slurm task environment, so plain mpirun sees 1 slot.
  - Use `kn1_testG_refdirInlet/run_steps_ssh.sh`: `HOSTS=node:24,...` plus
    `--prefix /share/software/user/open/openmpi/4.0.3 -x LD_LIBRARY_PATH -x PATH`.
- **Timings at 240 ranks:** step 1 about 4 min; step 2 about 1 s per iteration (2.7–3.3 s with live upwind
  directions).
- **Cluster events:**
  - an InfiniBand "Transport retry count exceeded" error on `sh02-17n16` killed one run (2026-10-26, job 49636076,
    which then ended NODE_FAIL);
  - the user decided to keep running on that node afterwards; no repeat was seen.
- **Corrections to earlier statements:**
  1. The end of step 1 is ~1.6e-2 ρ∞, not 0.4 (that was the IC).
  2. NS outward flow does **not** imply vacuum is the only steady state: DSMC also has outward flow with a
     finite base density.
  3. Larger β is more upwind and more robust, not less.

## 10. Round 3 results (in progress; plan in `aerof_base_drain_next_experiments.md`)

### 10.1 Phase 0 source checks (aero-f-2; 2026-10-27)

- **S1 (Gamma).** `NavierStokes.Gamma` multiplies the whole upwind dissipation term of every Roe/HLLE/HLLC flux, including the rotated-Riemann sub-fluxes (`FluxFcn.h:184`, `FluxFcnDesc.C:27`, `f77src/hlleflux.f:238`). It applies at first order too. Wall and farfield boundary fluxes don't use it.
- **S2 (step-1 flux).** Step 1 uses the same RotatedRiemann flux (three HLLE sub-fluxes) as step 2, with `PreCompute = Off`. `Flux` accepts Roe, VanLeer, HLLE, HLLC and RotatedRiemann; there is no Roe entropy-fix token.
- **S3 (symmetry).**
  - The `.top` surface type is `Symmetry`.
  - `Symmetry { Treatment = Strong }` zeroes v·n and replaces the normal-momentum row (`BcFcn.C`).
  - Normals come from the face geometry; `SurfaceData Nx/Ny/Nz` is used only for mesh motion.
  - At corners, stick walls take priority over symmetry, which takes priority over slip and inlet.
  - `SlipFixed` is weak only.
- **S4 (Galerkin advective operator).** No abort excludes `AdvectiveOperator = Galerkin`, but the Exact HLLE Jacobian ignores it, so the Jacobian is inconsistent. Separately, with `PreCompute = On` the RotatedRiemann Jacobian drops the dn/dV terms (`FluxFcnDesc.C:188`). Our "Exact" Jacobian was therefore never exact.
- **S5 (cut-offs).**
  - `DensityCutOff`/`PressureCutOff` are given in physical units (divided by the reference values, `IoDataCore.C:9597`).
  - The clip is applied after each Newton update (`SubDomain::checkSolution`), not in the flux evaluation.
  - With `CheckDensity`/`CheckPressure` On (the default), every clip repeats the step and halves the CFL.
  - `FluidModel.VerifyClipping = On` prints the clipped nodes.
- **S6 (fail-safe).**
  - FailSafe is forced Off when `Reconstruction = Constant`.
  - The persistent zero-gradient set is `DistNodalGrad::tag`. With `On` it is reset every pseudo-time step. With `AlwaysOn` it is **never reset**: it accumulates over the run and is saved in restarts (`references/DEFAULT.FIX`).
  - `CheckSolution` (default On) takes precedence: on a non-physical update the step is repeated and the CFL halved.
  - `ThresholdDeltaDensity`/`Pressure` are dead code.
- **S7 (probes).** Probes live under `Output { Probes { ... NodeN { ID | LocationX/Y/Z } } }`, not under `Postpro`. They are written every iteration, at most 3176, using `Postpro Width/Precision`.
- **S8 (AMR).** `PreRefine` fires only at iteration 0 and is skipped on a restart with RestartData. An earlier AMR session also found that `PreCompute = On` crashes after refinement. Test M will therefore use a gmsh refinement box, not AMR.
- **S9 (precision).** `results/*.bin` hold raw doubles. The precision of sower's xpost output could not be determined from this tree.

### 10.2 Tests J, K, L (existing outputs; Slurm jobs 49846933 and 49850253; outputs in `$SCRATCH/argon_cylinder_m10_aerof/round3/`)

**J: base mass budget.** Base region r ≤ 2D (≤ 1.5D where noted), |φ| ≤ 45°. Mass fluxes are per unit span, normalized by ρ∞U∞D.

| State | Mdot_adv | Mdot_num_est | ratio | M_CV/(ρ∞D²) | base min ρ/ρ∞ |
|---|---|---|---|---|---|
| Kn 1, test C (first order, held) | +0.0414 | 0.0202 | **2.05** (2.03 at 1.5D) | 3.38 | 1.7e-2 |
| Kn 1 baseline, end of step 1 (output 7) | +0.0411 | 0.0202 | 2.04 | 3.38 | 1.6e-2 |
| Kn 1 baseline, step 2 (outputs 12 → 40) | +5.2e-4 → +3.6e-4 | 0.021 | 0.02 | 3.16–3.18 | 9e-4 → 6e-8 |
| Kn 0.1, final (second order, partly refilled) | +0.043 (0.025 at 1.5D) | 0.017 | 2.45 (2.25) | 2.06 | 7.5e-4 |
| Kn 0.01, final, r ≤ 1.5D (farfield is 1.64D) | +4.1e-4 | 0.0114 | **0.036** | 0.81 | 0.32 |

- **Quadrature.** Doubling the points changes the results by less than 0.3%. All of Γ's inflow is across the two rays (the shear layers turning toward the axis); all of its outflow is through the arc.
- **Reading.**
  - The first-order steady base has a clear net advective outflow, about 2× the linearized first-order dissipation estimate. That is inside H1's O(1) band.
  - The Kn 0.01 control has ≈ 0 net outflow, as predicted.
  - At second order the outflow drops by about 100× while M_CV barely changes. The near-vacuum pocket holds negligible mass.
- **The two z-planes differ.** Over the base region, the max relative difference in ρ between the z = 0 and z = 0.05D planes is 10% for test C and up to 94% in step-2 states. The slab is not 2D in the base, which is relevant to H4 and test N.

**K: realizability and breakdown** (base region; NS medians reproduce the log's 0.2 / 4 / 340).

| State | base frac Rz > 1 | base median Rz (max) | stations flagged Rz > 1 | base median Kn_GLL, NS / DSMC |
|---|---|---|---|---|
| Kn 0.01 | 8.5% | 0.20 (1.22) | 6/30 | 0.21 / 0.18 |
| Kn 0.1 | 68% | 4.1 (2.0e3) | 16/30 | 8.1 / 1.9 |
| Kn 1, test C (first order) | 84% | 9.8 (4.3e2) | 22/30 | 24 / 32 |
| Kn 1 baseline (second order, drained) | 84% | 325 (6.2e7) | 20/30 | 4.9e3 / — |

- **Kn_GLL definition.** The velocity term is normalized by max(|u|, a). DSMC λ comes from the averaged n and T: the averaged SPARTA λ column is corrupted by dumps in which a cell held no particles.
- **The Kn_GLL > 0.05 flag is uninformative.** It flags all 30 stations at every Kn, and 93% of base nodes even at Kn 0.01, in NS and DSMC alike. A per-station flag needs a different threshold or definition.
- **Flags are only recorded.** They are in `round3/K/<tag>_station_flags.json` and are not applied anywhere.

**L: Kn 0.1 recirculation.**
- No output has reversed flow: the area of {u_x < 0} in the base is 0, and u_x > 0 all along the axis.
- The base drains from about iteration 550 to 1.4e-6 ρ∞ (near iteration 900), then refills to 2.9e-4 and 8e-4 ρ∞ at iterations 1500 and 1550.
- The refill is not recirculation-driven. It follows the last fail-safe activations (iterations 1435 and 1480).
- With `AlwaysOn`, every failing node and its neighbours become first order for the rest of the run (S6). A partly first-order base is therefore a candidate explanation for the refill (H3 at Kn 0.1 is not supported). Test P addresses this.

### 10.3 Phase 1: first-order runs (job 49861839; log `round3/phase1_49861839.log`)

All variants start from the same saved step-1 state (iteration 356, about 7,400 accumulated CFL). They then run stage 1b, at first order with Cfl0 = Cfl1 = 5 and Eps 1e-10, to iteration 1500, or until Eps is met. Every run had 0 fail-safes and 0 CFL cuts, and every base state is steady over its last ~500 iterations.

| Test | Change from C′ stage 1b | Accumulated CFL | Base min ρ/ρ∞ (final) | N(< 1e-3 ρ∞) | Drag Lx (N/span) | Final residual |
|---|---|---|---|---|---|---|
| C′ `kn1_testCprime` | none | 13,961 | **1.76e-2** | 0 | 1.7417e-2 | 1.5e-5 |
| H `kn1_testH_gamma0p5` | Gamma 0.5 | 19,737 | **1.58e-3** (÷11) | 0 | 1.8062e-2 (+3.7%) | 6.1e-8 |
| H `kn1_testH_gamma0p25` | Gamma 0.25 | 21,284 | **8.3e-5** (÷212) | 3,356 | 1.8464e-2 (+6.0%) | 6.8e-9 |
| I1 `kn1_testI_hllc` | Flux = HLLC | 21,710 (Eps met at it 973) | **2.31e-3** (÷7.6) | 0 | 1.7659e-2 | 9.9e-11 |
| I2 `kn1_testI_roe` | Flux = Roe | 21,709 (Eps met at it 975) | **2.29e-3** (÷7.7) | 0 | 1.7660e-2 | 9.8e-11 |
| I3 `kn1_testI_rrhllc` | RotatedRiemann, Flux2 = Flux3 = HLLC | 17,926 | **8.8e-3** (÷2) | 0 | 1.7594e-2 | 4.4e-7 |

**Verdict: H1 is supported.**
- The first-order base fill scales steeply with the numerical dissipation: roughly γ^3.5–4.4 in the γ sweep, against the 20% threshold. HLLC and Roe, which dissipate less at low |u|, fill the base 7.6× less (threshold ×2).
- Together with J (net advective outflow ≈ 2× the first-order dissipation estimate in test C, ≈ 0 at Kn 0.01), the first-order steady base is supplied by numerical density diffusion.
- First-order drag also depends on γ by several percent. The second-order drag is 1.7619e-2.

### 10.4 Phase 2: second-order robustness (job 49861873; log `round3/phase2_49861873.log`)

All cases start from the same step-1 state as Phase 1. Each changes one thing relative to A′, which is test A plus probes and output precision; A′ is identical to A. Values are at iteration 1000 (about 6,300 accumulated CFL) unless noted.

| Test | Base min ρ/ρ∞ | N(< 1e-3) | Fail-safes | Zero-gradient nodes (total / base) | Drag Lx | Notes |
|---|---|---|---|---|---|---|
| A′ `kn1_testAprime` | 1.54e-5 | 6,495 | 43 | 83 / 21 | 1.76185e-2 | max \|vz\| 33 m/s |
| N `kn1_testN_strongsym` | 1.29e-5 | 7,322 | 44 | 97 / 26 | **1.78048e-2 (+1.06%)** | **max \|vz\| 3.7e-12 m/s** (exact 2D); about 3× slower (2,593 s vs 851 s) |
| O `kn1_testO_galerkinadv` | — | — | — | — | — | **crashed:** SIGFPE (divide by zero) on the first residual; `AdvectiveOperator = Galerkin` does not run in this build with this deck |
| P `kn1_testP_failsafeOn` | 1.56e-5 | 5,520 | **280**, plus 6 CFL cuts | (`DEFAULT.FIX` not written with `On`) | 1.76122e-2 | residual 8.9e-6 at it 1000 |
| Q `kn1_testQ_floor1em6` (to it 2000, ~15,600 accumulated CFL) | reaches the 1e-6 floor at ~it 1500 | 10,270; N(< 1e-5) still rising (5,420) | 305 | 467 / 81 | 1.76179e-2 | residual 3.5e-3 at it 2000; **no fixed point yet** |
| Q `kn1_testQ_floor1em5` (to it 2000, ~16,200 accumulated CFL) | at the 1e-5 floor from ~it 1200 | 10,329, still rising | 177 | 275 / 47 | 1.76207e-2 (within **0.016%** of the 1e-6 floor) | residual 1.9e-3; max \|vz\| 54 m/s; **no fixed point yet** |

**Readings:**
- **CORRECTION (2026-10-27): test N did not use symmetry planes.** sower maps the `.top` name `Symmetry` to code 6
  (`/home/groups/cfarhat/Codes/sower/FluidDomain.C:63`), which AERO-F defines as `BC_POROUS_WALL_FIXED`. Symmetry is
  code 11, and no sower name produces it. `geo.py`'s module docstring already recorded this. So N's z-planes were
  porous walls, and `Symmetry { Treatment = Strong }` had no faces to act on. Every case built with
  `prep_argon_aerof.py --symmetry-planes` (T, R, M2) has the same porous-wall planes.
- **H4 is still not the cause.** N's porous-wall planes made vz exactly 0 without changing the drain.
- **Drag changed by about 1% with the porous-wall planes.** Whether that is the slip planes' spurious vz or the porous-wall BC's own effect is undetermined. Don't adopt N as "strong symmetry".
- **AlwaysOn isn't making the Kn 1 base first order.** Its persistent zero-gradient set is small: 83 nodes in total, 21 in the base.
- **Switching to `FailSafe = On` doesn't help.** The drain is unchanged and there are 6.5× more activations.
- **Neither floor (1e-6 or 1e-5) gives a fixed point by iteration 2000.** The floored set is still growing and the residual is higher (2–3.5e-3). Drag differs between the two floor levels by only 0.016%, inside the 0.1% acceptance, so the windward solution is insensitive to the floor.
- **Phase 3 is set up:** `round3/setup_phase3.py`, `run_phase3.sh` and `phase3_{setup,M,T,R}.sbatch`.

### 10.5 Phase 3 (jobs 49894740 M, 49894743 T, 49894745 R; logs `round3/phase3_{M,T,R}_<jobid>.log`)

- **Setup.** `round3/setup_phase3.py`; all z-planes `SlipFixed`.
- **First builds (`*_v1porous`) were superseded:**
  - their `--symmetry-planes` gave porous-wall z-planes;
  - v1's M box halved only the wall-distance field, which refined just r < ~1D.
- **M's mesh** (`kn1_testM_mesh`, 768,988 nodes vs 565,570).
  - Box: x 0–3D, |y| ≤ 2.6D.
  - In-box target size: 0.5·(0.0107D + 0.0104·(r − 0.55D)).
  - Median base h/D vs original: 0.0059 / 0.0107 at r 0.56–1D; 0.0092 / 0.0206 at 1–2D; 0.0140 / 0.0282 at 2–3D.
  - The 46-layer BL block is unchanged.

**M: mesh dependence (Kn 1)**

| Run | Base min ρ/ρ∞ | Mdot_adv (J) | Mdot_num_est (J) | ratio | Fail-safes | Drag Lx |
|---|---|---|---|---|---|---|
| C′ (first order, original mesh) | 1.76e-2 | 0.041 (test C) | 0.020 | 2.05 | 0 | 1.74169e-2 |
| M1 (first order, refined) | **1.30e-2 (−26%)** | **0.022 (÷1.9)** | **0.0096 (÷2.1)** | 2.30 | 0 | 1.74016e-2 (−0.09%) |
| A′ (second order, original), it 600 / 800 / 1000 | 7.6e-4 / 1.3e-4 / 1.5e-5 | | | | 43 | 1.76185e-2 |
| M2 (second order, refined), it 600 / 800 / 1000 | 6.9e-4 / 1.6e-4 / 4.0e-5 | | | | 15 | 1.76195e-2 (+0.006%) |

- **First order:** the dissipation estimate and the advective outflow both halve with h, and the base fill drops. H1's prediction holds.
- **Second order:** the drain track is essentially unchanged at matched accumulated CFL, so H2 (a resolution artefact) is not supported.

**R: Kn 0.25 benchmark** (`kn0p25_testR`; stub row = the Kn 1 row with n ×4; 427,898 nodes; 8D farfield; A deck, CflMax 10)
- Step 1 ended at the 500-iteration cap, residual 2e-5, base min 3.7e-2.
- Step 2 drained to 4.6e-6 ρ∞ by iteration 2000 (about 14,900 accumulated CFL). By then 5,971 nodes are below 1e-3 ρ∞, and it is still falling.
- 41 fail-safes; residual 2.6e-7; drag 4.1037e-2.
- AERO-F drains at Kn 0.25. The comparison with published no-slip NS (LeMANS) is pending the figure from the user.

**T: Kn 0.1 long run** (`kn0p1_testT_long`; 96 parts; Kn 0.1 deck with CflMax 1000 plus test A's limiter refresh and probes; to iteration 6000, more than 800,000 accumulated CFL, about 5× the previous run)
- **Base history:** it drains to 8e-6 ρ∞ around iteration 700, then refills to about 0.05 ρ∞ by iteration 900. It then stays at 0.046–0.055 ρ∞ through iteration 6000, with single-output spikes up to 0.2.
- **Flow and solver:** no reversed flow at any output; final residual 1.0e-7; CFL up to 1000 with 909 CFL cuts (repeated steps); 13 fail-safes.
- **The refill is fail-safe-made first order, not a converged second-order base.**
  - All 13 fail-safes fire at iterations 542–864, which is when the base drained and refilled.
  - Under `AlwaysOn` they left 4,829 nodes permanently zero-gradient, all at r = 0.50–0.53D (the near-wall BL band, |φ| up to 120°), i.e. 15.7% of base-region nodes. Kn 1's A′ had 83.
  - So Kn 0.1's filled base is most likely sustained by a permanent first-order strip along the lee wall, which is H1's numerical diffusion.
- **Discriminating test still to run:** T with `FailSafe = On`, so the tags reset every step.

### 10.6 Recipe and 1e-10 push (2026-10-28; `round3/run_conv1e10.sh`, logs `round3/conv1e10_<jobid>.log`, highkn_*.log)

**Recipe:**
- Step 1 unchanged.
- Step 2: CflMax 100, `Eps = 1e-7` (relative to step 1's initial residual), MaxIts 4000, `FailSafe = AlwaysOn`.
- Continuation: restart from the 1e-7 state with `Eps = 1e-10`, at most 4000 further iterations. The 1e-7 state is kept in `state_1e7/`.

| Kn (case) | 1e-7 at it | 1e-8 | 1e-9 | 1e-10 | Fail-safe its | Drag over last 100 its | Base min ρ/ρ∞ at end |
|---|---|---|---|---|---|---|---|
| 0.1 (`kn0p1_cfl100`, 24 parts) | 820 (11.5 min) | 1163 | 1356 | **1547** | 14% | 1.5e-8 | 1.6e-6 |
| 1 (`kn1_recipe`) | 780 (14 min) | 1184 | 1369 | **1581** | 45% | 2e-8 | 6e-10 (settled) |
| 5 (`kn5`) | 536 (5.5 min) | 731 | 790 | **848** (rerun 50067269 from the 1e-7 state) | 53% | — | ~1e-9 |
| 10 (`kn10`) | 582 (6 min) | 750 | 800 | **849** | 50% | 6.7e-7 | 3.3e-7 (still changing) |

- **Kn 5's first continuation did not fail numerically** (the rerun from `state_1e7/` reached 1e-10 at iteration 848). At iteration 639 (residual 2.4e-7) it aborted on an InfiniBand "Transport retry count exceeded on mlx5_0:1/IB", remote LID 881, the same LID as the 2026-10-26 failure. It is unfinished: neither converged nor stalled.
  - Its boundary negative pressures (r ≈ 36 D, 45–48° off the downstream axis) were repeating steps about every 2.6 iterations.
- **No case stalled.** Past 1e-7, each loses about one decade per 50–200 iterations.
- **Kn 0.1 at CflMax 100 drains like Kn 1.** The earlier "filled" Kn 0.1 (T, CflMax 1000) was the `AlwaysOn` first-order wall band.
- **The residual is still blind to the base.** Kn 10's base min moved from 1.7e-9 to 3.3e-7 ρ∞ while the residual reached 1e-10.

**Conclusion.** The recipe converges second-order AERO-F to 1e-10 at Kn 0.1, 1, 5 and 10. Kn 0.01 was already at 7.7e-13. Drag is converged to 1e-8–1e-6. The remaining issue is physical, not convergence: the near-vacuum NS base and the NS drag growing with Kn (Cd 4.3× DSMC at Kn 5, 6.4× at Kn 10).
