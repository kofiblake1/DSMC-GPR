# AERO-F base drain, round 3: discriminating tests and robustness changes

> **Status (2026-10-29): executed.** Results are in `aerof_base_drain_convergence.md` §10. Test N's premise was invalid:
> `Symmetry` surfaces are porous walls (code 6) in sower. Test O crashed (SIGFPE). M used a gmsh box, not AMR.
> The consolidated status is `docs/handoffs/data_generation_readiness.md`.


Status as of 2026-10-27. Companion to `aerof_base_drain_convergence.md`: **read that first**, because test letters A–G, run paths, scripts and the Kn 1 case setup are defined there.

This file was written off-cluster from that log plus the AERO-F 1.1 manual (Edition 0.1, 5 October 2026). Manual section numbers (§x.y) refer to that edition. Anything marked **[source]** has not been checked against `aero-f-2` and must be confirmed there before you rely on it.

**If you are an agent on Sherlock:** read `/etc/agents/AGENTS.md` first (Rule 12). Heavy work only inside a Slurm allocation; login nodes are for light editing and inspection.

---

## 0. Constraints (from the user, unchanged)

- **Limiter.** The Venkatakrishnan limiter stays, both type and `Eps = 0.1`.
- **No base Fixes.** No `Fixes` region (sphere/box/cone) in the base as a remedy.
- **No masking.** No lee-side masking in the data pipeline. Producing *flags* (test K) is fine; applying them is the user's decision.
- **No physics or numerics source changes.** That includes mass diffusion, wiring up Maxwell slip, and stress limiters.
  - Read-only source inspection is encouraged.
  - An *instrumentation-only* private build (counters and prints, no change to numerics) is allowed only where an item below says "instrumentation".
  - Build it outside `/home/groups/cfarhat/bin` and note it in the results.
- **Clock.** The clock is accumulated CFL. Back up `references/Solution.bin` and `Restart.data` before continuing any run.
- **One change per test.** Each test changes one thing relative to a named reference deck. Record the diff.

## 1. What is being tested

**H1 (working hypothesis).**
- At Kn ≳ 0.1 (certainly Kn 1), the second-order no-slip NS steady state has a near-vacuum base.
- Step 1's filled base is supplied by first-order numerical density diffusion, which vanishes as h → 0.

**Competing hypotheses** (from §6 of the log):
- **H2:** the drain is a second-order resolution artefact in the strong expansion (h-dependent).
- **H3:** a finite-density second-order steady state exists, but the pseudo-time path does not reach it. Kn 0.1's partial refill hints at this, at least at Kn 0.1.
- **H4:** something shared by both steps shows up only when dissipation is low: the one-layer extrusion with spurious vz, HLLE, the wall BC, or the farfield.

**Why H1 is plausible** (details in §9):
1. **Dissipation order.** At second order, AERO-F's β–γ scheme dissipates density at O(βh³), a fourth-derivative term. At first order it is O(h) second-derivative diffusion.
   - The drain is insensitive to β over a 3× range, to the gradient method, and to the rotated-Riemann directions. In other words, it is insensitive to the size of the O(h³) term.
   - Only first-order reconstruction holds the base.
2. **No physical mass diffusion.** Single-species NS has none, so mass can reach the base only by advection. In continuum flow the fill comes through recirculation, and neither NS nor DSMC recirculates at Kn 1.
3. **Realizability (proven).** In the base at Kn ≥ 0.1, the NS stress is not the second moment of any nonnegative distribution function (§9.3).
   - Violations begin exactly where the drain begins: Kn 0.01 is realizable, Kn 0.1 is violated, and Kn 1 is violated by about two orders of magnitude.

**If H1 is confirmed,** no AERO-F setting yields a converged second-order NS solution with a DSMC-like base. The achievable targets are listed in §7:
- **Path A:** a converged second-order solution with an honest, floored near-vacuum base plus physics-based station flags.
- **Path B:** a model change, which needs user approval.

## 2. Phase 0: source checks (no compute, do first)

Record the answers in the results section (§8).

| ID | Question | Needed for |
|---|---|---|
| S1 | Does `NavierStokes.Gamma` scale the dissipation of all three RotatedRiemann sub-fluxes, including at first order? The manual (§4.13.1) only says it applies when the flux is Roe or HLLE. **[source]** | Test H. If it does not, run H with plain `Flux = HLLE`. |
| S2 | Which flux does step 1 use (`FluidFileABL1.tmpl`)? Is it the same RotatedRiemann/HLLE ×3 setup as step 2? | Reference for H and I |
| S3 | What surface-type string do the `.top` file and sower use for symmetry planes? (The z-planes are currently `SlipFixed_3`.) How is `SurfaceData[id].Nx/Ny/Nz` read when `Symmetry.Treatment = Strong` (§4.11.4, §4.5)? What happens at nodes shared by a z-plane and the wall or farfield? **[source]** | Test N |
| S4 | Is `AdvectiveOperator = Galerkin` (§4.13.1) supported with `Flux = RotatedRiemann` and `Implicit.MatrixVectorProduct = Exact`? Is its Jacobian consistent with the residual? **[source]** | Test O |
| S5 | `FluidModel.DensityCutOff` / `PressureCutOff` (§4.9.1) on a body-fitted mesh: where is the clip applied (after each Newton update, before flux evaluation, or both)? How does it interact with `Newton.FailSafe` and `Time.CheckDensity/CheckPressure`? Does anything already count or print clipped nodes? **[source]** | Test Q |
| S6 | With `FailSafe = AlwaysOn`, the zeroed gradients persist at every failing node for all later iterations (§4.17). Where is that node set stored? Can it be counted or dumped? (instrumentation) Also, §4.17 note 2 says `Time.CheckSolution` "takes precedence" over FailSafe when both are on. Which mechanism actually fires in the existing step-2 logs: CFL halving with a repeated step, gradient zeroing, or both? **[source]** | Test P, and what "second order" means at the end |
| S7 | Do `Probes` (§4.4.2, up to 50 locations) write every pseudo-time step in steady runs? Which width and precision do they use (`Postpro.Width/Precision`, defaults 11/6)? | Full-history monitoring without sower |
| S8 | AMR on a body-fitted slice mesh (§4.28, supported for `Steady`, note 1): does `SelectionCriterion.PreRefine = On` work with a restart from `references/`, and with the ArtificialBoundaryLayer initial condition? | Test M via AMR instead of remeshing |
| S9 | Can `sower -merge` (or a direct reader of `results/*.bin`) give more than 5 significant digits? | Field-change monitors below about 1e-5 relative |

## 3. Phase 1: discriminating tests

### 3.1 Post-processing only (existing outputs, no new runs)

**J. Base mass budget.** New script: `scripts/aerof_base_mass_budget.py`.

*Inputs*
- The final output of test C (first order, base held).
- Baseline step-2 outputs at several output steps.
- The latest Kn 0.1 and Kn 0.01 states.
- Fields needed: Density, Velocity and Temperature. If Velocity or Temperature was not written, restart for one iteration with those added to `Postpro`.

*Geometry*
- Work on one z-plane with P1 interpolation on its triangulation. Check that the other plane agrees to 1e-3.
- Contour Γ is the boundary of the base region. It consists of:
  - the arc r = 2D for |φ| ≤ 45° (φ measured from the +x downstream axis);
  - the two rays φ = ±45° from the wall (r = 0.5D) out to r = 2D.
- The wall is excluded, since it carries no mass flux.

*Quantities, per unit span*
- `Mdot_adv = ∮_Γ ρ u·n ds`, with n pointing outward from the base region.
- `Mdot_num_est = ∮_Γ (a·h_loc/2) ∂ρ/∂n ds`. This is the linearized first-order HLLE density dissipation (§9.2), with a = sqrt(γRT) and h_loc the local mean edge length.
- `M_CV = ∫ ρ dA` inside Γ.

*Report*
- `Mdot_adv/(ρ∞U∞D)`, `Mdot_adv/Mdot_num_est` and `M_CV/(ρ∞D²)`.
- Use at least 2000 quadrature points and confirm that doubling them changes the results by less than 1%.

*Interpretation*
- **Why it works:** in a converged first-order solution, discrete mass conservation holds with the full numerical flux (central plus dissipation). Net advective outflow from a steady region is therefore exactly what the dissipation term is supplying.
- **H1 predicts** for test C a clearly positive `Mdot_adv` and `Mdot_adv/Mdot_num_est = O(1)`, roughly 0.3–3 (a heuristic band).
- **H1 is weakened** if `Mdot_adv ≈ 0` to quadrature accuracy.
- **Control:** for Kn 0.01 (converged, filled), expect `Mdot_adv ≈ 0` with recirculating inflow on part of Γ.

**K. Realizability and breakdown maps.** New script: `scripts/aerof_realizability.py`.

*Per node*
- Velocity gradient by area-weighted P1 element gradients or least squares.
- Stress `τ = μ(T)[∇u + ∇uᵀ − (2/3)(∇·u)I]` as a 3×3 tensor, with ∂/∂z = 0 and w = 0. Use the deck's Sutherland fit (2.235e-6, 275 K) and zero bulk viscosity.
- Pressure `p = ρRT` and the ratio `Rz = λ_max(τ)/p`.
- **Realizable ⇔ `Rz ≤ 1`** (proof in §9.3).

*Breakdown parameter*
- `Kn_GLL = max over Q ∈ {ρ, T, |u|} of λ|∇Q|/Q`. State which mean-free-path definition you use; preferably the VHS one consistent with SPARTA.
- Compute the same quantity from the DSMC grid dumps, whose λ column is available.

*Outputs*
- Maps of both quantities.
- The fraction of base-region nodes with `Rz > 1` and with `Kn_GLL > 0.05`, for test C and for the latest Kn 0.01, 0.1 and 1 states.
- A per-station flag file (`Rz>1`, `KnGLL>0.05`) for the pipeline stations. **Do not apply it.**
- A cross-check against the log's |τ|/p medians (0.2 / 4 / 340).

**L. Kn 0.1 recirculation check.** From the existing Kn 0.1 step-2 outputs, compute per output step:
- base min ρ;
- min `u_x` on the downstream axis for r ∈ [0.5D, 5D];
- the area of {u_x < 0} inside the base region.

Question: does the partial refill (4.5e-6 → 7e-4 ρ∞) coincide with a recirculation zone forming? If so, Kn 0.1 may have a filled second-order steady state (H3 at Kn 0.1); see test T.

### 3.2 Cheap runs (step 1 only, about 4–15 min each at 240 ranks)

**Reference C′.** Rerun the test C deck (first order) with these changes:
- `CflLaw.Cfl1 = 5` (and `Cfl0 = 5`, as in B's continuation), so pseudo-time keeps accumulating instead of parking at the 0.5 floor;
- `Time.Eps = 1e-10`;
- `MaxIts = 1500`.

Every comparison below is against C′ at matched accumulated CFL, both at about 7,400 and at the final value.

**H. First-order dissipation sweep.**
- *Runs:* C′ + `NavierStokes.Gamma = 0.5`, and C′ + `Gamma = 0.25` (subject to S1).
- *Measure:*
  - base min ρ/ρ∞;
  - axis ρ at r = 0.6, 0.75, 1 and 1.5 D;
  - N(ρ < 1e-3 ρ∞);
  - stagnation-line ρ and p, and drag (to see the windward side effect).
- *H1 predicts* base min ρ falls monotonically with γ.
- *H1 is weakened* if a 4× change in γ moves base min ρ by less than 20%. That threshold is a heuristic.
- If γ = 0.25 is unstable at first order, record it and keep 0.5.

**I. First-order flux swap.**
- *Runs:*
  - (I1) C′ with plain `Flux = HLLC` (no RotatedRiemann);
  - (I2) C′ with `Flux = Roe`;
  - optionally (I3) RotatedRiemann with `Flux1 = HLLE` and `Flux2 = Flux3 = HLLC`.
- *Rationale:* HLLE's first-order density dissipation stays near a/2 even where u → 0 next to the wall. HLLC and Roe dissipate an isolated contact or entropy wave in proportion to |u|.
- *H1 predicts* a markedly lower base fill with HLLC or Roe, by a factor of 2 or more (a heuristic threshold).
- *Watch for* a carbuncle or stagnation-line anomaly and record it. The base measurement is still usable if the base converges.

**Phase-1 verdict.**
- **H1 is supported** if J shows net advective outflow from a steady first-order base with `Mdot_adv/Mdot_num_est = O(1)`, *and* H or I shows the fill scaling with first-order dissipation.
- **H1 is in trouble** if J ≈ 0 and H and I are insensitive. In that case, move to M and T and treat H2/H3 as leading.

## 4. Phase 2: robustness changes (needed under any hypothesis)

- Validate each change once at Kn 1 on test A's step-2 deck.
- Then carry the changes forward cumulatively: N → N+O → N+O+P → N+O+P+Q.
- Report the drain track (base min ρ vs accumulated CFL) for every stage.

**N. Strong symmetry on the z-planes (exact 2D).**
- Retag the z-planes from `SlipFixed_3` to the symmetry surface type (S3), then add:
```
under BoundaryConditions { under Symmetry { Treatment = Strong; } }
under Surfaces { under SurfaceData[3] { Nx = 0.0; Ny = 0.0; Nz = 1.0; } }
```
- On a one-layer mesh every node lies in a symmetry plane. The strong treatment (§4.11.4) therefore imposes vz = 0 as a Dirichlet condition at every node.
- *Accept if* vz ≡ 0 to round-off, and windward quantities and drag are unchanged to about 1e-4 relative.
- *Record* whether the drain track moves. This is the H4 test.
- *Then:*
  - retry Kn 10 step 1, which failed at startup at nodes where |vz| ≈ |vx|;
  - rerun Kn 5 inside a proper allocation (it previously died from an MPI daemon loss, not numerically).

**O. `AdvectiveOperator = Galerkin` (§4.13.1), subject to S4.**
- With this option, reconstructed states enter only the (W_i − W_j) dissipation term. The centered term and the upwind matrix use nodal values.
- The manual's rationale: it avoids non-physical extrapolated states, and the centered term is second order by construction. The limiter is untouched.
- *Measure* fail-safe activations per 50 iterations against N alone, the drain track, and windward/drag changes.
- *Expect* far fewer fail-safes, and hence fewer global resets of the RotatedRiemann directions.
- Under H1, do **not** expect it to stop the drain.

**P. Fail-safe accounting: what "second order" means at the end.**
- *Why this matters:*
  - §4.17: `FailSafe = AlwaysOn` keeps zeroed gradients at every node that ever failed, for all later iterations. After 754 activations in the baseline, the permanent first-order set is unknown and possibly large.
  - Also note that `Time.ThresholdDeltaDensity/Pressure` (default 0.2, §4.16) switch individual nodes to first order for one step.
- *Final-phase deck settings:*
  - refresh the limiter: either test A's setting or `PreComputeLimiter = Off`. The manual pairs a *frozen* limiter with AlwaysOn.
  - `Newton.FailSafe = On`.
- *Report per 50 iterations:* the activation count and, via instrumentation (S6), the set of nodes with zeroed gradients.
- *Acceptance for a "second-order" claim:* either zero activations over the final 500 iterations, or a persistent set confined to the floored/NS-invalid region (Q, K), documented with its node count.

**Q. Floors, so a near-vacuum base can reach a fixed point.**
- *Deck changes* (place in the existing FluidModel[0] and Time blocks):
```
FluidModel[0] { DensityCutOff = 2.816e-13; PressureCutOff = 1.173e-8; }  // 1e-6 rho_inf, 1e-6 p_inf (floor state at T_inf)
Time { CheckDensity = Off; CheckPressure = Off; }
```
- `CheckDensity/CheckPressure = Off` is required. Otherwise every clipped step halves the CFL, and AERO-F stops at Cfl0/1000 (§4.16).
- *Runs:* two floor levels, 1e-6 and 1e-5 (applied to both ρ∞ and p∞).
- *Clip source:* clipping is a non-conservative mass source.
  - At steady state, the mass injected by the clip equals the net advective outflow from the floored set F: `Mdot_clip = ∮_∂F ρ u·n ds`.
  - Compute it with the J script on ∂F and report `Mdot_clip/(ρ∞U∞D)`.
- *Acceptance:*
  - windward and shoulder Cp, Cf, Ch and drag differ by less than 0.1% between the two floor levels;
  - outside F, the max relative nodal change is below 1e-6 per 50 iterations (needs S7/S9 precision);
  - the fail-safe criterion from P is met.
- *Convergence:* the residual will not reach machine zero at clipped nodes. Declare convergence on the field monitors in §6, not on `Time.Eps`.

**Monitoring for all Phase-2 and later runs.**
- Add `Probes` (§4.4.2) for Density, Pressure, Temperature and Velocity, using `NodeN { LocationX/Y/Z }` at mid-span z.
- The locations below assume the cylinder is centred at the origin with the freestream along +x (check the `.geo`). R = 0.1524 m.
- If probes honour `Postpro.Precision` (S7), set it to 12.

| Group | Locations (r from centre; φ from +x) | Count |
|---|---|---|
| Downstream axis | r = 0.6, 0.75, 1, 1.5, 2, 3, 5 D at φ = 0 | 7 |
| Off-axis base | r = 0.75 D and 1.5 D at φ = ±20°, ±40° | 8 |
| Shoulder | r = 0.55 D at φ = ±90° | 2 |
| Stagnation line | r = 0.55 D and 0.7 D at φ = 180° | 2 |
| Undisturbed freestream | one point upstream of the bow shock | 1 |

## 5. Phase 3: mesh dependence, long runs, benchmark

**M. Mesh-dependence test (open direction 1 of the log).**

*Option AMR* (no mesher change), subject to S8. The block below is a sketch: check every member against §4.28 before using it.
```
under AdaptiveMeshRefinement {
  Mode = Dimensional;
  BisectionStrategy = Arbitrary;          // Refine3D = 0 does not apply to the Isotropic strategy (§4.28)
  Refine3D = 0;  NormalDirection = Z;     // slice mesh: never split z-edges
  MaximumAspectRatio = <set>;             // §4.28 note 2: guard against element degeneration
  under RefinementDomain { Type = Cylinder;
    under Cylinder { Point_x = 0.0; Point_y = 0.0; Point_z = <zmin - eps>;
                     Normal_x = 0.0; Normal_y = 0.0; Normal_z = 1.0;
                     Radius = 0.9144; Length = <span + 2 eps>; } }        // r < 3D
  under SelectionCriterion[1] {
    Type = APriori;  PreRefine = On;  NumLevels = 1;
    MinimumEdgeLength = 1.3e-3;           // "half the minimum permissible edge size": splits edges longer than ~2.6e-3 m
    under RefinementDomain { Type = Box;
      under Box { X0 = 0.0; X1 = 0.92; Y0 = -0.92; Y1 = 0.92; Z0 = <zmin - eps>; Z1 = <zmax + eps>; } }  // downstream half
  }
}
```
- The criterion-level and AMR-level domains intersect, giving the downstream half-disk r < 3D.
- Base cells are about 0.011D = 3.4e-3 m, so this roughly halves h there. After a dry run, check the refined edge-length distribution and adjust `MinimumEdgeLength`.
- The 300-point wall polyline spacing is about 3.2e-3 m, so lee-side wall edges will also be bisected, with the new nodes lying on the polyline. Note this in the results.
- The manual warns that slice refinement with Arbitrary bisection can degrade mesh quality. That is acceptable for this diagnostic but **not** for the production grid study.

*Option GMSH* (fallback, and cleaner): add the refinement box already planned in `src/rarefied/aerof/geo.py` (r < 3D, |φ| < 60°, half cell size), then redo the decomposition.

*Runs on the refined mesh:* first order with C′ settings, and second order with A + N + O (plus Q if needed).

*Predictions*
- **H1:** first-order base min ρ drops with h, and `Mdot_num_est` from J roughly halves. The second-order drain track vs accumulated CFL is essentially unchanged.
- **H2:** the second-order drain changes materially with h.

**T. Kn 0.1 long run.**
- *Setup:* A + N + O (+ P), with probes on, run to at least 3× the previous accumulated CFL.
- *Track:* base min ρ and axis `u_x` (as in L).
- *If* it settles into a filled, recirculating steady state with no fail-safes, Kn 0.1 can be closed out at second order with no model change. Report this separately: it would place the threshold between Kn 0.1 and 1.

**R. Kn 0.25 benchmark (optional, after T).**
- *Why:* this is the Lofthouse/Boyd/Wright case, for which published no-slip NS results (LeMANS) exist over Kn 0.002–0.25.
- *Build* with `scripts/prep_argon_aerof.py`, using n∞ = 4 × n∞(Kn 1) = 1.699e19 m⁻³. Confirm the mean-free-path definition matches the other cases.
- *Run* A + N + O.
- *Compare* the base/wake density with the published NS contours; the user will supply the figure.
  - For reference, at Kn 0.05 the published CFD wake was denser than DSMC and separated near 120° from the stagnation point.
- *Interpretation:* if AERO-F drains at Kn 0.25 where the published NS did not, the numerics are back under suspicion.

## 6. Monitors and convergence definitions

- **Base region:** r < 2D, |φ| < 45° from +x, as in the log.
- **Clock:** accumulated CFL; use the one-liner in §9 of the log.
- **Tracked per output step or probe:**
  - base min ρ/ρ∞;
  - N(ρ < 1e-3 ρ∞);
  - fail-safe activations;
  - first-order node count (P);
  - drag;
  - stagnation-point q_w and p_w.
- **Steady means all of:**
  - outside the floored set, the max relative nodal change in ρ, p and |u| is below 1e-6 per 50 iterations (if 5-digit xpost blocks this, use probes and S9);
  - drag is steady to 1e-6;
  - the fail-safe criterion from P holds.
- **The residual alone is not enough.** The global residual is density-weighted and blind to near-vacuum nodes; it fell steadily while the base drained. Treat it as necessary but not sufficient.

## 7. Decision gate: report to the user, then stop

**Report** in the §8 format:
- the Phase 0 answers;
- the J, K and L numbers;
- the H and I table;
- the N, O, P and Q outcomes;
- M, T and R if run;
- a one-line verdict on each of H1–H4.

**The user then decides between two paths.**

- **Path A (no source changes):**
  - converged second-order NS everywhere with N + O + P + Q;
  - an honest, floored near-vacuum base at Kn ≥ 0.1;
  - lee-side stations flagged by `Rz > 1` or `Kn_GLL > 0.05` (from K);
  - a grid-convergence study on windward and shoulder quantities.

  This meets the second-order standard. The corrector would need a different base for the flagged stations.

- **Path B (source change; do not start):**
  - add `∇·(D∇ρ)` to the continuity equation in the Galerkin viscous operator, with D ≈ 1.32 μ/ρ for argon (Sc ≈ 0.76) and consistent momentum and energy terms;
  - this is contested as hydrodynamics (Öttinger, Struchtrup & Liu 2009), so it would be framed as a rarefied-regime closure and applied at every Kn for consistent training data.

**Do not implement any model change before the user decides.**

## 8. Results: where and how to record

- Append "§10 Round 3 results" to `aerof_base_drain_convergence.md`, and update its §6 (ruled out / hypotheses) and §7 (open directions).
- Leave `DECISIONS.md` to the user.
- **One row per test**, with these columns:
  - ID and run directory;
  - deck diff against its reference;
  - accumulated CFL reached;
  - base min ρ/ρ∞ at matched accumulated CFL;
  - N(<1e-3 ρ∞);
  - fail-safes, and the first-order node count where available;
  - drag;
  - verdict.
- **Suggested run directories** under `$SCRATCH/argon_cylinder_m10_aerof/`:
  - `kn1_testCprime`;
  - `kn1_testH_gamma0p5`, `kn1_testH_gamma0p25`;
  - `kn1_testI_hllc`, `kn1_testI_roe`;
  - `kn1_testN_strongsym`, `kn1_testO_galerkinadv`, `kn1_testP_failsafeOn`;
  - `kn1_testQ_floor1em6`, `kn1_testQ_floor1em5`;
  - `kn1_testM_amr` (or `kn1_testM_refbox`);
  - `kn0p1_testT_long`, `kn0p25_testR`.

## 9. Background (reference)

**9.1 Second-order dissipation is O(βh³).**
- Start from the reconstruction formula in the log: `V_ij = V_i + (0.5−β)(V_j−V_i) + β ∇V_i·d`.
- The jump between the two edge states is `V_ji − V_ij = β[2(V_j − V_i) − (∇V_i + ∇V_j)·d] = −(β/6) d³ V''' + O(d⁴)`, for smooth V and exact gradients. It is a trapezoid-rule residual.
- The upwind term γ|A|(V_ji − V_ij) is therefore a fourth-derivative dissipation. This is consistent with the manual's "third-order dissipation error" (§4.13.1).
- At first order the same term becomes γ|A|(V_j − V_i), an O(h) second-derivative diffusion.
- This derivation is mine, not taken from the source; check it against `Edge.C:774` / `RecFcn.h:143`.

**9.2 Diffusion magnitudes in the base** (order of magnitude only; Kn 1, base cells h ≈ 0.011D):

| ρ/ρ∞ | T [K] | ν = μ/ρ [m²/s] | Kinetic self-diffusion ≈ 1.32ν | First-order HLLE ≈ a·h/2 | NS |
|---|---|---|---|---|---|
| 1.6e-2 | 500 | 7.2e3 | 9.4e3 | 0.70 | 0 |
| 1.6e-2 | 1000 | 1.2e4 | 1.6e4 | 0.99 | 0 |
| 2.7e-3 | 500 | 4.2e4 | 5.6e4 | 0.70 | 0 |

- How the columns were computed:
  - ν uses the deck's Sutherland fit.
  - The HLLE value is linearized with wave speeds u ± a; the density-row dissipation is about a/2 regardless of u.
  - The 1.32 factor and Sc ≈ 0.76 for argon are from Greenshields & Reese (EUCASS 2007).
- Kinetic self-diffusion exceeds the numerical fill by about 10⁴, and NS has none at all.
- So step 1's DSMC-like base density is a coincidence of magnitude, not of mechanism.

**9.3 Realizability (proven).**
- For any f ≥ 0, the pressure tensor `P_ij = ∫ m c_i c_j f dc` is positive semidefinite.
- With P = pI − τ: the moment set is realizable ⇔ λ_max(τ) ≤ p.
- The condition is also sufficient at second order, because any PSD P is realized by an anisotropic Gaussian.
- With tr τ = 0, the eigenvalues of τ lie in [−2p, p], so |τ_ij| ≤ 2p and ‖τ‖_F ≤ √6 p.
- The log's |τ|/p medians are 0.2 (Kn 0.01), 4 (Kn 0.1) and 340 (Kn 1).

**9.4 Why this matters for the corrector.**
- A Maxwellian base near 1e-7 ρ∞, against DSMC near 3e-3 n∞, would need a zeroth-order Hermite correction of order 10⁴–10⁵.
- No converged NS solution fixes that in the base region.
- The design of no-slip NS plus a-posteriori slip/jump assumes O(Kn) degradation. That holds windward, but not in the lee at Kn ≥ 0.1, and a wall-level correction cannot repair a bulk density error.

## 10. References

- Boyd, I. D., Chen, G., Candler, G. V. (1995). Predicting failure of the continuum fluid equations in transitional hypersonic flows. *Phys. Fluids* 7(1), 210–219.
- Greenshields, C. J., Reese, J. M. (2007). The structure of shock waves as a test of Brenner's modifications to the Navier–Stokes equations. *J. Fluid Mech.* 580, 407–429.
- Greenshields, C. J., Reese, J. M. (2007). The structure of hypersonic shock waves using Navier–Stokes equations modified to include mass diffusion. EUCASS, paper 2.11.02.
- Guermond, J.-L., Popov, B. (2014). Viscous regularization of the Euler equations and entropy principles. *SIAM J. Appl. Math.* 74(2), 284–305.
- Lofthouse, A. J., Boyd, I. D., Wright, M. J. (2006). Effects of continuum breakdown on hypersonic aerothermodynamics. AIAA 2006-993. Journal version: *Phys. Fluids* 19, 027105 (2007).
- Nazarov, M., Larcher, A. (2017). Numerical investigation of a viscous regularization of the Euler equations by entropy viscosity. *CMAME* 317, 128–152.
- Öttinger, H. C., Struchtrup, H., Liu, M. (2009). Inconsistency of a dissipative contribution to the mass flux in hydrodynamics. *Phys. Rev. E* 80, 056303.

## 11. Unverified items (confirm before relying on them)

- **Source behaviour:** every Phase 0 item (S1–S9).
- **Derivation:** the O(βh³) derivation in §9.1 is mine, not from the source.
- **Estimate:** the HLLE density-diffusion estimate is a linearized order-of-magnitude figure.
- **AMR block:** assembled from the §4.28 member lists and never run.
- **Symmetry surface:** the tag name is unknown.
- **Literature:** the published Kn 0.25 wake density was not checked. Only the Kn 0.05 wake statement was confirmed, and only from an excerpt of AIAA 2006-993.
- **Thresholds:** the 20%, factor-2, O(1) ratio, 0.1% and 1e-6 values are judgment calls, not derived.
