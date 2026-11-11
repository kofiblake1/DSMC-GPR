# Data-generation readiness: recipes, decisions, experiment log, sampling status, loose ends

Status as of 2026-10-29, recipes updated 2026-11-10. This is the consolidated record of the data-generation recipe and
its history. It supersedes the scattered statements in older docs, which are listed in §1 together with what is stale in
each.

> **Campaign v2 is running (2026-11-04 →).** For its status, data map, conventions, failure taxonomy, first analysis
> and open items, start at **`docs/handoffs/campaign_v2_status_and_analysis.md`**. Recipe changes since 10-29 are in
> L20–L32 below and DECISIONS M22–M24.

**If you are an agent on Sherlock:** read `/etc/agents/AGENTS.md` first (Rule 12). Heavy work only inside a Slurm
allocation, and pack multi-node jobs onto whole nodes (`--nodes=N --ntasks-per-node=24`, `-p cfarhat`).

---

## 1. Where things are documented

| Topic | Authoritative now | Older / stale |
|---|---|---|
| Decisions E1–E4, M1–M13 | `docs/decisions/DECISIONS.md` (2026-10-29 amendments at the end) | the original M3, M6 and M11 texts (amended) |
| AERO-F recipe, convergence history | **this file §2.1**; `docs/handoffs/aerof_base_drain_convergence.md` §10 (results), §3–§9 (history) | `aerof_base_drain_convergence.md` §2–§3 ("never converges", CflMax 1000, Eps 1e-18 as the recipe); `argon_cylinder.md` (1.64 D O-grid, 256-point wall, Kn 0.002–0.25); `config/cases/argon_cylinder_kn0p*.yaml` |
| Round-3 test plan | `docs/handoffs/aerof_base_drain_next_experiments.md` (executed; results in convergence §10) | its test N ("strong symmetry") premise, which was invalid |
| AERO-F mesh pipeline | `docs/handoffs/aerof_mesh_and_case2.md`, `PIPELINE.md` [4a] | `PIPELINE.md:24` ("hyperbolic extrusion"), `PIPELINE.md:197` (20 D), `config/schema.md` (no `extrude` topology) |
| DSMC stage recipe | **this file §2.2** (from the code: `sparta/deck_air.py`, `sparta/stage2.py`, `sparta/stage3.py`, `scripts/stage3_decks.py`) | `PIPELINE.md` [2]/[3] (pickles, "unwritten" region generator) |
| Stations, sampling | **this file §2.3–§2.4** | DECISIONS M6 ("frozen normal offset", amended); `PIPELINE.md:121-130` ("format open") |
| Hermite targets (A, B), density | **this file §2.5**; `src/rarefied/moments/{targets,half_range}.py` docstrings | DECISIONS M11 ("proposed", resolved in direction) |
| Base state / CFD features ([4c]) | `PIPELINE.md` [4c] and Contract D | `PIPELINE.md:501-504` FILL IN (already filled at :441-461) |
| Campaign / sampling design | **this file §4**; `src/rarefied/campaign.py`; `config/campaigns/*/campaign.json` | none in markdown before this file |
| Memory (for agent sessions) | `~/.claude/projects/-home-users-kofib-DSMC-GPR/memory/*.md` | — |

Other stale pointers:
- `README.md:12, 70, 82, 86, 117, 246` point to the superseded `argon_cylinder_cfd.md`, call [4c] unwritten, or call
  `features/` empty.
- `PIPELINE.md:538-548` (registry counts), `:613` (`aerof/` empty), `:624`, `:634`.

## 2. Final recipes (what to run)

### 2.1 AERO-F (CFD base state)

**Mesh** (`scripts/prep_argon_aerof.py` → `aerof.pipeline.run_case`, `farfield_topology="extrude"`):
- **Wall:** the SPARTA surface polyline itself (300 points on the cylinder; identity enforced to 1e-9 m).
- **Boundary-layer block:** marched off the wall to 0.05 D; first cell `dn = blmesh.first_cell_for(D, Re_D)`, growth
  1.05. The gmsh outer region has a wall-distance threshold size field.
- **One-layer extrusion:** z thickness 0.05 D.
- **Farfield:** circular, radius = max(table[Kn] × D, 8 λ∞). The cylinder table is 0.01: 1.64, 0.1: 2.5, 0.25: 8,
  1: 25, 5 and 10: set by 8 λ∞ (37 D, 74 D). Far-field cell cap = max(0.05 D, λ∞/20, 0.15 D at Kn 1).
  - **Not yet a general rule; see L4.**
- **z-planes:** `SlipFixed` (weak slip).
  - **Do not use `Symmetry`.** sower maps it to code 6 = `BC_POROUS_WALL_FIXED`, and no sower name produces
    `BC_SYMMETRY` (11) (`/home/groups/cfarhat/Codes/sower/FluidDomain.C:63`).
- **Partitioning:** 240 parts (10 × 24-core nodes) for the 25–74 D domains; 24–96 parts are enough for about 100k
  nodes.

**Step 1** (template `FluidFileABL1.tmpl`, unchanged):
- **Numerics:** ArtificialBoundaryLayer initial condition, `Reconstruction = Constant`, Approximate Jacobian.
- **CFL and stopping:** Hybrid CflLaw (Cfl0 1, CflMax 25, floor 0.5); Eps 1e-6, MaxIts 500.
- **Outcome:** converges at every Kn tested, in 330–470 iterations, or reaches the 500 cap at about 1e-5 (Kn 0.1).
  The 19–32 CFL cuts at iterations 0–2 are a normal startup transient.

**Step 2** (template `FluidFileABL2.tmpl`; **recipe folded into the template on 2026-10-29**):
- **Numerics:** Linear reconstruction, Venkatakrishnan limiter (Eps 0.1) with `PreComputeLimiter = On`,
  least-squares gradients, Beta 0.5, Gamma 1.
- **Flux:** RotatedRiemann (3 × HLLE, `PreCompute = On`).
- **Solver:** Exact Jacobian, BackwardEuler, GMRES(200)/RAS, `FailSafe = AlwaysOn`.
- **CFL and stopping: `CflMax = 100`, `Eps = 1e-8` (since 2026-11-03, L26/M22; was 1e-7), `MaxIts = 4000`.**
  - Eps is relative to **step 1's initial residual**: the restart file carries that reference
    (`TsDesc.C:1380`).
- **Optional 1e-10 continuation:** restart from the 1e-7 state with `Eps = 1e-10` and 4000 more iterations
  (`round3/run_conv1e10.sh`).
- **Why CflMax 100:**
  - CflMax 1000 limit-cycles at Kn 0.1 and bursts at the farfield at Kn 1.
  - CflMax 10 is stable but about 2.5× slower to 1e-7.
  - CflMax 100 with the 1e-7 stop reaches 1e-7 at every Kn tested.

**Convergence check** (residual alone is not sufficient, because it is blind to the near-vacuum base):
- residual ≤ 1e-7 on a clean (non-fail-safe) iteration;
- drag steady to 1e-5 or better over the last 50–100 iterations.
- The 8–9e-5 values printed on fail-safe iterations are an artefact of that one evaluation, not the solution
  residual.

**Post-processing:**
- sower merge into `<sim>/<tag>/postpro/`, then `scripts/build_targets.py --postpro-tag <tag>`.
- Gradients are P1-reconstructed (`aerof/stations.py`).

### 2.2 DSMC (SPARTA) multi-step recipe (as coded)

1. **Stage 1** (`sparta/deck_air.write_case`):
   - **Grid:** base cell about λ∞, J nested 2×2 refinement levels in an inner box of 1.2× the body extent.
   - **Particles:** fnum = n∞/ppc_stage1; start from vacuum.
   - **Time step:** dt = min(dt_mct·τ, transit-cell·h_in/U).
   - **Length:** `flowthroughs_stage1` flow-throughs, rounded up to the 1000-step averaging period. Averages and a
     restart are written at the end.
   - **Inflow:** on xlo, ylo and yhi, so the flow must be along +x.
2. **Stage 2** (`stage2.size` from the stage-1 dump):
   - **Refinement:** λ_ref = 10th percentile in a 2-cell wall band; `k = ceil(log2(h_in/(0.5 λ_ref)))` refinement
     levels (at most 6), each a quantile box plus a distance band.
   - **Time step:** dt2 = min(dt1, 0.5 τ_ref, 0.5 h/(|u|+c̄)).
   - **Length:** max(2 flow-throughs, 2000 steps).
3. **Stage 2b (refill):** fnum ÷ f with f = 2^k ≤ 8, chosen by the stage-3 budget, for at least 2 more flow-throughs.
4. **Stage 3 sampling** (`scripts/stage3_decks.py`, `sparta/stage3.py`; campaign flags in `scripts/dsmc_chain.sh`):
   - **Budget:** ≥ 400 particles in the emptiest station, n_sample = max(1000, 2e6 raw samples / emptiest).
     `--max-sample` caps the length.
   - **Campaign since 2026-11-04 (L27/L28, M22/M23):** `--max-sample 300000 --kappa-c 0.2 --kappa-max-sample 2000000
     --n-blocks 10`.
     - Steps = max(min(300k, budget over all stations), min(2M, budget over the curvature-limited stations)).
     - The refill decision ignores curvature-limited stations.
     - The window is written as 10 consecutive blocks.
   - **Decorrelation:** min(5 τ_wall, 2 L/U).
5. **Moving on is a human decision.** `scripts/stage2_check.py` reports Cd drift, the pitot ratio and Kn_cell, and
   gates nothing.

### 2.3 Stations (decided: thickness from DSMC; same geometric regions on both solvers)

- **Layout:** 30 stations by arc length on the wall polyline (12° = 10 segments each on the cylinder). Vertices
  turning more than 30° become corner stations.
- **Turning cap (since 2026-10-31, L23):** any other station whose wall turns more than 20° is split into
  equal-turning pieces, each at least δ long. Rounded noses therefore get several stations, and the station
  count varies by shape (v03: 42).
- **Regions:** each station is a union of convex slab and wedge parts (`sparta/stations.build`) and is checked by
  Monte Carlo (`validate`).
- **Thickness ("thin" set `stage3_00_thin`):** δ = max(min(c λ_wall, cap·L), floor).
  - c = 0.25, cap = 0.01 L, floor = floor_cells·h_finest (default 0).
  - **Since 2026-10-30 (L20):** the stage-3 time step is dt3 = min(dt2, min δ / (3 c̄(T_w))). The time step,
    not the station, yields to the "≥ 3 wall-molecule steps across a station" rule.
  - **The old rule** was floor = max(floor_cells·h_finest, 3 c̄(T_w)·dt2). It thickened hot-wall stations to
    3× δ on v08.
  - The regular set uses c = 1, cap = 0.05.
  - On the Kn 1 cylinder every thin station hits the cap (3.05 mm).
- **Curvature limit (since 2026-11-03, L24/L27, M22):** δ ≤ 0.2/κ on curved walls (`--kappa-c 0.2`). Stations
  thinned by it are flagged `kappa_limited` in `stations.json`. Sharp vertices (> 30°) are not limited.
- **Files:** `out/<set>/stations.txt` (read by `fix ave/histo_stations`) and `stations.json` (segments, frames, δ,
  budget, flags, `n_blocks`, `block_steps`).
- **AERO-F side:** the same wall node indices.
  - **Features:** wall-node values, trapezoid length-weighted over the station's segments; this is the deploy form,
    available at any fluid-mesh wall node.
  - **Diagnostics:** area averages over the station polygons.

### 2.4 Velocity-distribution sampling

- **Station figure (2026-10-29):** `python3 scripts/plot_stations.py <case> [--set stage3_00_thin]` writes
  `out/<set>/stations.png`. It is read-only and draws the as-built stations:
  - whole body and three zooms over the sizing-dump cells, coloured by Kn_cell;
  - λ_wall and δ along the wall, with the constraint that sets δ;
  - expected vs sampled particles per station (per species);
  - validation summary.
  Runtime is 4–30 s.

- **Command:** one `fix ave/histo_stations` (nevery 10; Nfreq = n_sample; cell weighting).
  - **Air (M18, L21):** one fix per species with the `erot` keyword, writing `hist_N2.<step>.bin` and
    `hist_O2.<step>.bin`.
  - **Campaign (M23):** Nfreq = n_sample/10, giving 10 block files per species that sum exactly to the window
    (`mixture.Stations` sums them; `block=k` reads one).
  - `scripts/block_noise.py` turns the blocks into `targets_noise.json`.
- **Binning:** 3D histogram in the station frame (t, n, z), **±8000 m/s, 160 bins per axis** plus edge bins.
  This is the campaign standard from 2026-10-29 (DECISIONS M20). Pre-10-29 argon data used ±5000/100.
- **Edge gate:** edge-bin weight below 1e-3 per station (`targets.check_edges`).
- **Output:** binary file `hist.<step>.bin` (`io/histo_stations.py`).
- **Density:** n_dsmc = total weight / (n_samples × station gas area).

### 2.5 Hermite targets and base Maxwellian

- **Base Maxwellian** (deploy-consistent, per wall node or station):
  - T = T_w + T_jump; u_t = u_slip;
  - n_cfd = p_w/(k T).
  - Slip and jump use the **bounded** form: the CFD value at ξ = λ and ζ = 2γ/(γ+1)·λ/Pr, with the probe capped at
    0.25 D. This amends M3's linear form, which diverged in wakes.
- **(A) Full range:**
  - **Expansion:** one Maxwellian about (u_slip, 0, 0) with σ² = vs·kT/m, probabilists' Hermite, K = 3–5,
    vs = 1, 2.
  - **Moments:** Cp and Ch exact from K ≥ 3–4. Cf is a half-range moment and is poorly represented at high Kn
    (28–39% at Kn ≥ 1).
- **(B) Half range (decided 2026-10-21, kept alongside A):**
  - **Incoming half** (v_n < 0) about the CFD Maxwellian.
  - **Outgoing half** about the wall Maxwellian (T_w, Γ_out = Γ_in). Ideal diffuse: c_000 = 1, others 0.
  - **Basis:** orthonormal Hermite in t and z, half-range polynomials in |v_n|.
  - **Moments:** exact for Γ_in and Cf at K ≥ 2, Cp at K ≥ 3, Ch at K ≥ 4.
- **Density (decided 2026-10-28; targets implemented 2026-10-29, DECISIONS M11/M18):**
  - **Decision:** the coefficients must reproduce the fluxes **with the CFD density**, since the model never sees
    n_dsmc.
  - **Current code:** the pmf is normalized (c_000 = 1) and the check moments use n_dsmc. `density_ratio` =
    n_dsmc/n_cfd is stored separately.
  - **Plan:**
    - density-absolute coefficients a = (n_dsmc/n_cfd)·c (for B: ×w_h per half);
    - learned in factored form, log(n_dsmc/n_cfd) plus shape;
    - flux loss computed with n_cfd.
- **Station table:** `features/station_table.py` holds 27 nondimensional inputs (geometry, freestream, CFD wall) and
  the targets above.

## 3. Experiment log and outcomes (2026-10-21 → 10-28)

Full tables are in `aerof_base_drain_convergence.md` §5–§10, and the run directories are under
`$SCRATCH/argon_cylinder_m10_aerof/`.

| # | Experiment | Outcome |
|---|---|---|
| 1 | Kn 1 at CFL ≤ 100 (25 D) | Outer-boundary shock reflection, a burst after the CFL law ramped 0.5 → 100; the final output step unphysical |
| 2 | Kn 1 at CFL ≤ 10 | Bursts gone. Apparent non-convergence = fail-safe print artefact; base region drains to 6e-8 ρ∞ (DSMC ~3e-3) |
| 3 | A: limiter refresh (Eps 1, Freq 50) | Same drain, fewer fail-safes. Frozen limiter **not** the cause |
| 4 | B: live rotated-Riemann directions (± CFL floor 5) | Same drain at matched pseudo-time; 2.7–3.3× slower per iteration |
| 5 | C: first order, long run | Holds a filled base (1.7e-2 ρ∞), steady |
| 6 | β = 0.25 / 1/3 / 0.75 (β = (1−κ)/2) | All drain. Fail-safes 156 / 95 / 28 vs 43 at 0.5: larger β is more robust |
| 7 | Weighted LS, Galerkin gradients | Drain identically |
| 8 | G: rotated-Riemann reference direction = inlet | Identical (source: reference only permutes n1/n2) |
| 9 | AERO-F Maxwell slip BC | Dead code (no caller, ZeroConstant = 0, no T jump) |
| 10 | J: base mass budget | First-order outflow ≈ 2× the numerical-diffusion estimate; Kn 0.01 ≈ 0. **H1 supported** |
| 11 | K: realizability, breakdown | Rz > 1 in 8.5 / 68 / 84% of base nodes at Kn 0.01 / 0.1 / 1. Kn_GLL > 0.05 is uninformative as a flag |
| 12 | H: first-order γ sweep | Base min 1.76e-2 → 1.58e-3 → 8.3e-5 for γ 1 → 0.5 → 0.25. **H1 supported** |
| 13 | I: HLLC, Roe at first order | Fill ÷7.6 |
| 14 | N: "symmetry" z-planes | Actually porous wall (code 6). vz = 0, drain unchanged, drag +1.06% (cause unattributed) |
| 15 | O: Galerkin advective operator | SIGFPE on the first residual |
| 16 | P: `FailSafe = On` | Same drain, 6.5× more fail-safes |
| 17 | Q: density/pressure floors 1e-6, 1e-5 | No fixed point by iteration 2000; drag insensitive (0.016%) |
| 18 | M: base-refined mesh (h ÷ 2) | First-order fill and diffusion estimate ÷2. Second-order drain unchanged. **Not H2** |
| 19 | R: Kn 0.25 benchmark | Drains like Kn 1 (no published figure to compare against yet) |
| 20 | T: Kn 0.1 long run, CflMax 1000 | "Refill" to 0.05 ρ∞ came from `AlwaysOn` first-order tags (4,829 nodes along the lee wall) |
| 21 | CFL 100 vs 10, time to convergence | CFL 10 is 2.2–2.6× slower to 1e-6 and 1e-7 |
| 22 | **Recipe (CflMax 100 + Eps 1e-7)** | 1e-7 in 5.5–14 min at Kn 0.1, 1, 5 and 10 |
| 23 | **1e-10 continuation** | Reached at Kn 0.1 (it 1547), 1 (1581), 5 (848) and 10 (849); no stall. Drag converged to 1e-8–1e-6 |
| 24 | NS drag vs DSMC | Cd ratio 1.0 / 1.1 / 2.0 / 4.3 / 6.4 at Kn 0.01 / 0.1 / 1 / 5 / 10 (no-slip shear) |
| 25 | Hermite (B), K = 4, about the slip-corrected CFD base, with n_dsmc | Windward Cp 0.3–0.6%, Cf 0.9–2.0%, Ch 1.9–4.7% of peak at **all** Kn up to 10 |
| 26 | Density ratio n_dsmc/n_cfd | Windward 0.12–1.02; lee 18 – 5e5 at Kn ≥ 1 (the drained NS base) |

**Conclusions:**
- Second-order AERO-F converges at high Kn with the recipe.
- Hermite (B) can represent the DSMC wall fluxes at every Kn up to 10, given the density.
- The remaining hard part is **density**: the corrector must supply a ratio that reaches 1e5 on the lee side.
- NS wall fluxes and the lee-side base are physically wrong at Kn ≥ 1. That is the correction the method exists
  to learn.

## 4. Dataset design status

**Shapes:**
- `scripts/my_shapes/dataset/manifest.csv`: 140 shapes, 7 families (2026-10-14).
- `dataset_sharp/manifest.csv`: 20 sharp diamonds (10-16).
- Drawn with seeded random draws (`make_dataset.py:57-58`).

**Flow-condition campaign** (`src/rarefied/campaign.py`, `scripts/sample_campaign.py`):
- **Current design (2026-11-04, M24): `config/campaigns/air_m5-10_80-120km_kn0.05-5_tw500-2500/`.**
  - 250 cases (265 drawn, seed 20261104; `excluded_cases.txt`). Kn 0.05–5 log-uniform, otherwise the same ranges.
  - Running as campaign v2, root `$SCRATCH/air_campaign_v2`; see `campaign_v2_status_and_analysis.md`.
- **Superseded design (Kn 0.01–5):** `config/campaigns/air_m5-10_80-120km_kn0.01-5_tw500-2500/`.
  - 200 cases, optimized Latin hypercube (seed 20261016): Mach 5–10, altitude 80–120 km, log-Kn 0.01–5,
    T_wall 500–2500 K.
  - **Gas:** N₂/O₂ air (0.79/0.21).
  - **Freestream:** ρ and T∞ from USSA 1976 (T∞ 187–359 K); L = λ∞/Kn (1.2 mm–152 m); Re_L 1.5–997.
  - **Shapes:** 160 unique, 25 cases per family across 8 families (40 shapes repeat).
- **Superseded:** the earlier 75-case design (Kn 0.05–5, T_w fixed at 500 K).

**What has been run:** (the lines below are the 10-29 state; superseded)
- **Since then:** the air validation set (11 cases, `$SCRATCH/air_validation_v1_240`, final recipe); campaign v1
  (cancelled after 3 cases, L30); campaign v2 (running, 137 of 250 done on 2026-11-10).
- Only SPARTA smoke and stage-3 tests on 4 campaign cases (`$SCRATCH/sparta_campaign_{smoke,test}`).
- **No campaign case has an AERO-F case.**
- The `myshapes_run0*` cases are argon, Mach 10, T_w 500 K and 0.3048 m, not campaign rows.

## 5. Loose ends before the long run

**Update 2026-10-29, L1 decided (DECISIONS M18, M19):**
- **Scope:** air is the priority. Mixture VDFs are mass-weighted (per-species histograms combined in
  post-processing), and the energy flux is translational.
- **Validation first:** a 10-shape air validation set plus a reference air cylinder, before the campaign.
- **Work order:**
  1. ~~Per-species histograms and mixture (ρ-based) targets, plus the CFD-density contract (L5, L10).~~ Done
     2026-10-29 (M18 implementation, M11). Untested in SPARTA so far: the first air stage 3 is the test.
  2. ~~Case-dependent histogram range (L7).~~ Done 2026-10-29: fixed ±8000/160 plus an edge gate (M20).
  3. ~~Station fixes (L8, L9, L11).~~ Done 2026-10-29.
  4. ~~AERO-F air builder from manifest rows (L3) and the farfield rule (L4).~~ Built 2026-10-29 (M21);
     test job 50197969.
  5. ~~Regenerate the manifest (L2) and select the validation cases.~~ Done 2026-10-30:
     the 200-case manifest was regenerated (stale copy kept as `manifest_2026-10-16_stale.csv`), and
     `air_validation_v1` was drawn (M19 table).
  6. ~~Ledger and gates (L12).~~ Built 2026-10-31 as the per-case driver `scripts/run_case.py`:
     - **Usage:** `--manifest M --root ROOT --cases c1 c2 … [--after JOBID] [--dry-run]`.
     - **Chain per case** (scripts under `ROOT/jobs/<case>/`, all with `afterany` dependencies):
       1. prep (1 task): AERO-F build with 240 partitions;
       2. aerof (10 nodes × 24 = 240 ranks): steps 1 + 2;
       3. dsmc (240 ranks): `scripts/dsmc_chain.sh`, SPARTA stages 1 → 2 → (2b) → 3, resumable;
       4. post (1 task): full-precision merge, ppwall, xp2exo;
       5. targets (1 task): `case_targets --ch total`, `plot_stations`, `rot_check`, `case_gates`.
     - **Ranks:** every heavy job runs on 240 ranks (user decision 2026-10-31: the same rank count for
       consistency). The 240-rank jobs run strictly one at a time, within and across cases.
     - **Gates and ledger:** `scripts/case_gates.py` (tentative limits in `GATES`) writes `gates.json` and the
       ledger `ROOT/ledger.json`. On v08 everything passes: drag drift 0.01%; Cp 1.0, Cf 2.1, q_rot 1.7 and
       total Ch 3.6% of peak.
     - **Z_rot:** kept at 5, SPARTA's default constant relaxation (user decision 2026-10-31).
     - **First real case:** v03_biconvex_12 (job chain 50575165–50575259).
     - **Superseded 2026-11-02 for campaign runs (user preference):** all cases go in ONE allocation.
       - **Launcher:** `scripts/run_campaign.py --manifest M --root ROOT [--cases …] [--time 3-00:00:00]`
         writes one 10-node, 240-rank job.
       - **Worker:** `scripts/campaign_worker.sh` runs the cases back to back. Per case,
         `scripts/case_pipeline.sh` does the AERO-F build, AERO-F, then SPARTA, all on 240 ranks, with
         postpro in the background.
       - **Finish step:** `scripts/case_finish.sh` (targets and gates) runs in the background while the next
         case starts.
       - **Resuming:** every stage skips when its output exists, so resubmitting resumes after a time-out.
       - **Single cases:** `run_case.py` remains for one-off reruns.
     - **v03 after the L23 turning cap:** Cf 2.6%, q_rot 0.7%, total Ch 2.1% (pass). Cp 7.8% fails, see L24.
     Since 2026-10-31 the gates also cover rotation:
     - every air stage 3 samples the `erot` moments (automatic in `stage3.py`);
     - targets carry θ_r;
     - gate: the station q_rot must match SPARTA's surface erot (etot − ke), within about 3% of the peak
       |Ch_total|;
     - Ch is judged as the total against etot (M18 revision).
     - Older air sets without `erot` sampling (e.g. v08 `stage3_00_thin_dt`) have θ_r = NaN and need a
       stage-3 rerun.
  7. Run, then review.

**Update 2026-10-30: first air DSMC test (v08_fourier_blob_4: Mach 5, T_w 2500 K, Kn 0.063, job 50313007)**
- **Chain:** stages 1 → 2 → 2b (ppc ×8) → 3 ran unattended in 24 min on one node, using the new
  `scripts/stage2_decks.py`.
- **Per-species fixes:** SPARTA accepted them (`mixture hs_N2/hs_O2`, `HS_N2/HS_O2 ... mix`).
  - Memory: 3.01 GB/rank and 72.3 GB per node, as predicted.
  - Output: 80 MB per case.
  - Edge weight: 0.
- **Mixture combine:** n_N2/n_O2 median 3.74 (freestream 3.76; base up to 4.76); m_mix within 0.5%; histogram
  density vs cell averages ±2%.
- **Surface check:**
  - Cp 0.87% of peak; Γ_in 5.0%; Cf 6.6%.
  - Ch 33% with the full two-half energy flux, but 9.5% with the diffuse-wall closure (E_in − 2kT_w Γ_in).
  - Argon Kn 1, for comparison: all about 3–4%.
- **Cause (new loose end L20):** the δ floor 3 c̄(T_w)·dt binds at every segment, giving δ = 14.5 mm against
  the intended about 5 mm.
  - Stage 2 added no levels (Kn_cell ≈ 9), so dt is stage 1's transit dt.
  - The hot wall makes c̄_w about 1360 m/s.
  - Thick stations let collisions, including rotation–translation exchange, change the re-emitted half
    before it is sampled.

**Update 2026-10-30: v08 end to end (first air case through every stage)**
- **AERO-F:** `build_aerof_case.py` built 152k nodes on 48 ranks, farfield 1.7 L; Sutherland error 4.8%
  wall to stagnation.
  - **Step 1 stalled:** GMRES failed at CFL 25 and the CFL fell to its 0.5 floor, leaving the residual at
    2e-4 at the 500-iteration cap. This case's wall (2500 K) is hotter than T₀ (1124 K).
  - **Step 2 recovered:** 1e-7 at iteration 907, 406 iterations, 28 fail-safes, 11 min.
  - **Gate implication:** a stalled step 1 is not a failure by itself; judge the case on step 2 (M17).
- **Targets:** `scripts/case_targets.py` is the new generic per-case driver (extraction, targets,
  `targets.png`), set `stage3_00_thin_dt`. Errors vs the DSMC surface, % of peak:
  - **Histogram:** Cp 1.0, Cf 3.2, Ch 2.9 (diffuse-wall closure).
  - **Hermite B, CFD density (contract):** v1 K≥4 gives 1.0 / 3.2 / 2.9, so truncation adds nothing.
    K3 gives Ch 3.3; v2 K3 gives Ch 16.
  - **Hermite A:** Ch 13–66%, so the full-range fit is not usable for energy on this hot wall.
  - **Without the density term:** Cp would be off by 10%.
- **Density ratio ρ_dsmc/ρ_cfd:** 0.69–0.98 on the windward side, up to 5.2 in the base.
- **NS no-slip wall vs DSMC:** Cp 11%, Cf about 1.8×, Ch about 2× (about 1.5× counting only NS's
  translational conduction share, Eucken 0.77). Same signs and shapes.

**Update 2026-11-03: validation set complete** (`$SCRATCH/air_validation_v1_240`, job 50834959). All 11 cases
ran back to back on 240 ranks in 5 h 49 min; v04 took 48 min and v02 1 h 23 min.
- **Solvers:** every AERO-F run reached 1e-7, and every DSMC chain completed with drag drift ≤ 0.5%.
- **Gates:** 5 pass (v02, v07, v08, v09, v10).
- **Flux targets** (Hermite B v1_K4, CFD density, θ_r rotation), non-corner stations:
  - **Cf, q_rot and total Ch pass on all 11:** Cf ≤ 3.0%, q_rot ≤ 1.7%, total Ch ≤ 4.4%.
  - **Cp passes on 8 of 11.** It fails at rounded leading edges (L24): v05 17.1%, v06 12.8%, v03 7.8%.
- **Other failures:**
  - **AERO-F drag steadiness** (residual at 1e-7, but drag still changing by more than 1e-4 over 100
    iterations): v05 3.9e-4, v06 2.8e-4, v01 1.7e-4.
  - **Station geometry validation:** v00 (concave c_blob: max wall distance 1.09 δ, coverage 92.4%), v04
    (coverage 96.8%, limit 97%), v01 (1.012 δ).
- **θ_r spans −0.88 to +0.36.** It is positive (T_rot,in > T_cfd) only on the cold-wall, low-Kn cases v02
  and v04.

**Blockers** (decide or fix before launching):
- **L1 Validation scope vs campaign scope.** Everything above is validated for **argon, Mach 10, T_w 500 K,
  T∞ 200 K, a 0.3048 m cylinder**. The campaign is **air**, Mach 5–10, T_w up to 2500 K, T∞ 187–359 K, sharp
  shapes, and scales from mm to 150 m.
  - Either narrow the campaign, or run a small validation set first: air at M5 and M10, T_w 500 and 2500 K, one
    sharp and one blunt shape, at about 3 Kn.
- **L2 The campaign manifest is stale.** *Resolved 2026-10-30:*
  - Regenerated with the 10-19 rules.
  - λ now uses SPARTA's definition (`flow/gas.py`), 7.6% longer than before, so L is 7.6% larger.
  - Re_L now uses the VSS/Wilke μ.
  - New columns: AERO-F farfield, cell size, node and partition estimates, and DSMC stage-2/3 upper-bound
    cost.
  Original: `campaign.py` RULES changed on 10-19 (`inner_cell_max_L`,
  `margin_max_L`), after the 10-16 manifest was written. Regenerate it before use.
- **L3 No AERO-F builder from manifest rows.** *Resolved 2026-10-29 (M21):*
  `scripts/build_aerof_case.py` / `aerof/case_builder.py`. It covers the air gas model, the per-case
  Sutherland fit, the recipe decks and the partition rule. Original:
  - `prep_myshape_case.py` hard-codes argon / Mach 10 / 500 K / 0.3048 m and a 1.64 D farfield.
  - A general builder needs: the λ-based farfield rule, the recipe decks, an air gas model (γ 1.4) with transport
    consistent with SPARTA's air VSS, and partition sizing.
- **L4 Farfield rule is a per-Kn cylinder table, and not monotone** *Resolved 2026-10-29 (M21):
  max(1.64, min(27.1 Kn, 25), 8 Kn) L, with cell size max(0.05, Kn/20, ff/160) L. It still needs validating
  on sharp shapes and at Mach 5.* Original: (Kn 1 needs 25 D, more than 8 λ∞ = 7.4 D).
  Arbitrary Kn and shapes need a continuous rule, for example max(f(Kn)·L, 8 λ∞), with f fitted to 1.64 / 2.5 / 8 /
  25 at Kn 0.01 / 0.1 / 0.25 / 1. It should be validated on a sharp shape and at Mach 5.
- **L5 Density contract.** *Targets done 2026-10-29: shape plus log ratio, and `*_abs` coefficients with
  moments from ρ_cfd. Flux-loss training is left for the model stage.* Original: Implement density-absolute coefficients and the factored log-ratio + shape form with a
  flux loss computed with n_cfd. Then re-check the figures with n_cfd (currently n_dsmc).
- **L6 Lee-side base density.** Choose between the NS base as-is (ratios up to 5e5) and a free-molecular/ballistic
  blended base density gated by Rz or Kn_GLL. This is a methodology decision.
- **L7 Histogram range.** *Resolved 2026-10-29 (M20): a fixed ±8000 m/s grid with 160 bins, and edge weight
  gated below 1e-3.* Original note: ±5000 m/s is fixed. Air at Mach 10 with T∞ up to 359 K has U∞ ≈ 3800 m/s and stagnation
  temperatures of about 7000 K (σ ≈ 1500 m/s), so it will clip. Make the range case-dependent, e.g.
  U∞ + 5 σ(T_max), and report the edge-bin weight.

**Fix before the run** (code):
- **L8 Wrap-around stations.** *Resolved 2026-10-29:*
  - `stations.json` now stores the full `segs`.
  - `sparta/stations.station_segments()` reads it, or reads old `[first, last]` files wrap-aware.
  - Used in `aerof/stations.py`, `histo_surface_check.py` and `hermite_convergence.py`.
  Original: `stations.json` stores only `[first, last]` segments, so a station past index 0 breaks
  (offset ≠ 0, repeats). Store the full segment list.
- **L9 Station order.** *Resolved 2026-10-29: `targets.py`, `histo_surface_check.py`,
  `hermite_convergence.py` and `plot_cfd_vs_dsmc.py` match by station id.* Original: `targets.build` zips stations by position without checking `id`. Match by id.
- **L10 Wrong masses and gas hard-coding.** *Resolved 2026-10-29:*
  - `reconstruct/flux.py` now requires `m_spec`; `pipeline.py` passes its legacy 6.36e-26 explicitly.
  - Gas comes from `flow/gas.py`.
  - `hermite.py`'s `m_spec` argument is unused.
  - `stage2.size` defaulting to air is correct.
  Original note:
  - `hermite.py` and `reconstruct/flux.py` default to `m_spec = 6.36e-26` (argon is 6.63e-26), and
    `moments/pipeline.py` relies on that default.
  - `stage2.size` defaults to the air mass.
  - Argon is hard-coded in `targets.py` and `aerof/stations.py`.
- **L11 Cylinder-only diagnostics.** *Resolved 2026-10-29 (helpers in `sparta/stations.py`):*
  - **Angle:** Φ = −θ_c, the angle about the centroid with 0 facing upstream. It equals the old cylinder
    angle to 4e-14°.
  - **Windward:** n·U ≤ 0, i.e. the wall faces the flow; the cylinder shoulders are included as before.
  - **Corner stations:** flagged (`diag_corner`, `corner`) and reported separately.
  - **Pitot check:** only on segments whose normal is within 5° of upstream (8 segments on the cylinder).
    It is skipped for a sharp leading edge with an attached shock.
  - **Argon:** the figures are unchanged.
  - **Not changed:** the min-x stagnation statistic in `stage2.size`, which is report-only; flow is always +x
    and shapes are rotated instead.
  Original: `diag_angle_deg`, the windward |Φ| ≤ 90 masks, the stagnation band at min-x and
  the 6-segment pitot check all assume a cylinder. Generalize them (θ_c already exists), and handle corner
  stations.
- **L12 Unattended gates.** Stage-2 steadiness is judged by a human, and `stage2.size` has no caller in the
  pipeline. A long run needs automated pass/fail gates (Cd drift, pitot ratio, Kn_cell, AERO-F residual + drag)
  and a per-case status ledger.
- **L13 Stage-3 statistics on the lee side.** The Kn 1 thin set was capped at 150k sampling steps, against the 376k
  the budget wanted, with 5.3 particles in the emptiest station. Set a policy: minimum particles, maximum steps,
  or larger lee stations.
- **L14 `cell_inner_m` mismatch** in `case.json` (6.1 mm recorded vs 4.76 mm actual) is only corrected on one
  code path.

**Planning:**
- **L15 Cost.**
  - **AERO-F:** about 18 min on 240 cores (≈ 70 core-hours) per large-domain case to 1e-7; about 10 core-hours for
    small domains.
  - **DSMC:** stage-1 alone is estimated at 24.6 core-hours for all 200 cases, and that is a lower bound.
    Stage 2/3 are not yet estimated; c179 used 5.5M particles against 4.2M estimated.
  - Estimate the full campaign before committing.
- **L16 Storage.** All results are on `$SCRATCH` (90-day purge). Plan archival to Oak or `$GROUP_HOME`, add registry
  entries, and commit the campaign directories and configs. A large body of work (round-3 scripts, configs,
  handoffs) is uncommitted.
- **L17 Never-run study and train/test split.** The M4 wall-gradient (dn) study was never run, so dn is calibrated
  on run24 only. Also decide whether the 40 repeated shapes are intended, and if so how they're handled in the
  train/test split.
- **L18 Cluster fault.** Recurring InfiniBand "Transport retry count exceeded" with remote LID 881 (jobs 49636076,
  50034394). Whether to report it to SRCC is the user's call.
- **L20 Station floor too thick on hot walls / unrefined grids.** The floor 3 c̄(T_w)·dt follows the stage-2
  dt. Proposed fix: keep δ = max(min(0.25 λ, 0.01 L), floor_cells·h_fin) and set the stage-3 dt to
  min(dt2, δ/(3 c̄_w)), so the time step shrinks instead of the station thickening. *Accepted and implemented
  2026-10-30 in `scripts/stage3_decks.py`. v08 retest: set `stage3_00_thin_dt`, δ 4.95 mm, dt 1.22 µs, sampling
  300k steps (budget-capped), on 120 ranks (job 50326556; the one-node job 50325526 was cancelled).*
  **Result (9.4 min on 120 ranks):** vs SPARTA's surface, % of peak, max / rms:
  - Γ_in 2.2 / 0.6
  - Cp 0.96 / 0.26
  - Cf 3.2 / 1.1
  - Ch 3.1 / 1.0 with the diffuse-wall closure (13 / 3.8 with the full two-half energy flux)

  At 14.5 mm the figures had been Γ_in 5.0, Cf 6.6, Ch 32.7 / 9.5. **L20 resolved.**
  - **Notes:** `histo_surface_check.py` now defaults to `--density weight`. The cell-average density is
    biased once stations are thinner than a cell, and it caused a single-station outlier.
  - **Cost:** thinner stations mean fewer particles, so the budget hit the 300k-step cap here.
  - **Energy:** the full two-half energy flux still misses SPARTA's wall value by up to 13% on this
    2500 K wall. The re-emitted half changes within even a 0.25 λ layer (rotation–translation exchange), so
    the Ch target should use the incoming half plus the wall closure, which is modality B.
- **L21 Rotational energy is about 35% of the wall energy flux (v08).**
  - **Measurement:** SPARTA's surface etot − ke gives a rotational flux of 0.53× the translational flux at
    every windward station. Equilibrium kinetic theory gives 0.5 (kT vs 2kT per molecule).
  - **Consistency:** NS with γ 1.4 conducts translational + rotational energy, so it must be compared with
    DSMC etot, not ke.
  - **Comparison:** NS / DSMC total is 1.34 at the peak and 1.50 over the windward side; Cf peak ratio 1.84.
  - **Impact:** this contradicts M18 decision 3 ("translational only"). It needs a decision on how the Ch
    target includes rotation.
  - *Resolved 2026-10-30 (M18 revision):*
    - The `erot` sampling was added to the fix. SPARTA was rebuilt, with BIGBIG kept; the old binary is
      `spa_mpi.bak_20261030`.
    - `stage3.py` adds the keyword for gases with rotation.
    - Targets carry `rot`.
    - `case_targets.py --ch total` plots the total.
    - v08 set `stage3_00_thin_rot`: q_rot within 4.8% of the surface erot, and total Ch within 3.6% of etot.
- **L22 AERO-F xpost precision.**
  - **Problem:** `sower -merge` defaults to `-precision 4`, i.e. 5 significant figures. At 2500 K that
    quantized NS q_w into steps of about 15% of its peak.
  - **Fix:** the builder's `postpro.sh` now merges with `-width 18 -precision 10`, and v08 has been
    re-merged.
  - **Still to redo:** the argon cases' wall gradients (T ≈ 500 K, steps of 0.01 K) should be re-merged too.
- **L23 Stations on small-radius noses (2026-10-31, v03_biconvex_12).**
  - **Problem:** equal-arc stations left each rounded tip in one station whose wall turns 149°. The
    largest turn at any single vertex is 2°, so the 30° corner rule never fires. The histogram, in one
    frame, mixed two faces, and it was the only station off: Cp 9.6%, Cf 43%, Ch 18% for the raw histogram;
    Hermite B total Ch 34%. Everywhere else the agreement was 0.5%.
  - **Fix (user decision):** `stations.build(..., max_turn_deg=20)` splits any non-corner station turning
    more than 20° into equal-turning pieces, each at least δ long.
  - **Effect:** v03 has 42 stations (max 24° each); v08 has 31.
  - **Memory:** about 4.3 GB per rank at 42 stations with 2 species, within the node limit.
  - **Status:** v03's stage 3 is being rerun; the old set is kept as `stage3_00_thin_nocap`.
- **L24 Cp under-predicted at a sharp leading edge (v03, open).** After the L23 split, the four smallest tip
  stations (Φ 7–9°, peak Cp ≈ 2.4) have Hermite B (v1_K4) Cp 6–8% of peak low. The rest of the wall is
  within 1%. Candidates:
  - Hermite truncation where the stagnation-point distribution is strongly non-Maxwellian;
  - the remaining 24° of turning per tip station;
  - a δ-limited split.
  To be checked against the raw histogram Cp.
  - **Update 2026-11-02 (v05_diamond_3):** the cause is vertices with radius ≪ δ.
    - The turning split produced 0.05 mm × 0.4 mm slivers, and the raw histogram Cp there is off by 9–17%.
      The rest of the wall is within 1–3%.
    - Options: (a) sample at wall impact (a surf-collision hook, SPARTA source); (b) a minimum piece arc of
      δ, with corner flagging and exclusion; (c) run now, decide later.
    - **User chose (c):** the validation set runs with the current stations, and stage 3 of the affected
      cases is rerun once a method is chosen.
  - **Campaign job 50811405** ran only v05: the `while read` worker lost the case list to mpirun's stdin.
    It is fixed (`03f70cc`) and resubmitted as job 50834959.
- **L25 Concave stations and the validation metric (2026-11-03, resolved).**
  - **Concave walls (v00 c_blob):** chord slabs left an uncovered gas sliver at the wall (coverage 92–96%)
    and reached 1.09 δ.
    - **Fix:** concave sag is limited to 2% of δ (convex stays at 10%). v00: 174 → 198 slabs, 1.01 δ, 98.8%.
  - **Validation metric (v04 ellipse):** it compared each station with the local δ, although a slab is built
    with the smallest δ of its segments.
    - **Fix:** it is now judged against the built δ. v04: 99.3%, stations unchanged.
  - **Gate:** the max wall distance limit is now 1.02 δ.
  - **Stage-3 reruns:** only v00 and v06 change stations. Their old sets are kept as
    `stage3_00_thin_preconcave`. The nine others are re-validated (`scripts/revalidate_stations.py`) and
    re-gated. Job 50921648.
  - **Result (35 min):** **7 of 11 now pass** (v00, v02, v04, v07, v08, v09, v10). The rest fail only on:
    - **Cp at rounded leading edges (L24):** v03 7.8%, v05 17.1%, v06 12.8%;
    - **the AERO-F drag-steadiness gate:** v01 1.7e-4, v05 3.9e-4, v06 2.8e-4 (limit 1e-4).
    v00 is Cp 2.0, total Ch 1.2; station coverage is ≥ 97.2% on every case.
- **L26 AERO-F drag drift at the 1e-7 stop (2026-11-03, resolved by test).** On v01, v05 and v06 the drag still
  varied by 1.7–3.9e-4 over 100 iterations at 1e-7.
  - **Test:** continuing to 1e-8 (job 50926243) took 3–18 min per case at 240 ranks, and the drag variation
    fell to 1.4e-5 / 3.8e-6 / 4.1e-6. The drag values changed by ≤ 0.05%. v01 now passes every gate.
  - **Recipe (user decision 2026-11-03, L27):** stop at 1e-8 everywhere.
- **L24 prototype result (job 50927043, δ ≤ 0.2 R via `stage3_decks --kappa-c 0.2`, set `stage3_00_thin_k`).**
  - **Mechanism:** across the four cases checked, the station Cp error is controlled by δ·κ: ≤ 0.7% below
    0.1, up to 8% for 0.3–1, 5–33% above 1.
  - **Cp improves on every case:** v05 17.1 → 5.6%, v03 7.8 → 1.5%, v06 12.8 → 4.9%. **v03 passes
    everything** (Cf 1.1%, total Ch 1.2%).
  - **v05 and v06 got worse on Cf / total Ch** (9.8 / 9.2%, 3.8 / 9.4%). The worst stations are the thinnest
    (7–25 µm) and see only 2–8 particles per sample (0.7–2.5e5 raw). This is noise or a thin-station bias;
    to be separated with longer sampling (stage 3 took only 3–5 min).
- **L27 Curvature limit adopted; fixed sampling count; gates split (2026-11-03, user decisions).**
  - **1M-step test (job 50950713, v05/v06, set `stage3_00_thin_k1m`):** at 3.3x the samples the Cf / total-Ch
    errors of the curvature-limited stations fell to v05 3.1 / 5.1% and v06 4.0 / 6.2% (Cp 3.6 / 3.6%).
    - v05 is pure noise: RMS error x0.46 (Cf, Ch) against 1/sqrt(3.3) = 0.55, signs flip, mean ~0.
    - v06 is mostly noise, plus a fixed error of about 1.6% RMS (Ch) / 0.9% (Cf), almost all at the
      leading-edge station 32 (phi 9.6 deg, 4.6 particles per sample: Ch +9.4 -> +6.2%, Cf +3.7 -> +4.0%).
      Suspected cause, not checked: curvature varying along the station.
  - **Decisions:**
    - Production stage 3 uses the curvature limit delta <= 0.2/kappa (`dsmc_chain.sh --kappa-c 0.2`).
    - Sampling is a **fixed 300k steps** for every case (`stage3_decks --n-sample 300000`): time first. A
      per-station target sample count is deferred.
    - The refill / sampling budget is computed over the lambda-rule stations only, so thin curvature-limited
      stations do not force an 8x refill; their stations carry `kappa_limited` in `stations.json`.
    - **Gates:** Cp is gated over every non-corner windward station; Cf, q_rot and total q_w are gated over
      the lambda-rule stations only, and reported for the curvature-limited ones
      (`targets_kappa_limited_*`). The GP noise term is expected to absorb the unbiased sampling noise.
    - **AERO-F (L26):** Eps 1e-8 everywhere (template `FluidFileABL2.tmpl`); the residual gate is 1.05e-8 and
      reads the latest `log_step2*.out`.
  - **Caveat:** curvature-limited stations can be a large share of a rounded body (24 of 46 on v05, 17 of 45
    on v06), so on those shapes the Cf / Ch gates rest on the flat-face stations.
  - **Fixed:** `stage3.expected_counts` reported 0 particles for thin stations (no Monte-Carlo point inside
    the bounding box); it now retries with more points on its own stream, then falls back to the polygon.
  - **Storage:** results stay on `$SCRATCH` until Oak is available (L16). Campaign job time limit: 7 days.
- **L28 Cp on rounded noses needs 2M steps; batch-means noise output (2026-11-04, user decisions).**
  - **Sampling rule fix (L27):** the forced 300k made short-budget cases 5-50x slower (v04 6k -> 300k steps,
    about 5 h). Sampling is min(budget over all stations, 300k); the refill decision still ignores the
    curvature-limited stations.
  - **Cp test (job 51016204, v05/v06 at 2M steps, set `stage3_00_thin_k2m`):** Cp 5.6 / 4.9% (300k) ->
    3.6 / 3.6% (1M) -> **2.86 / 2.45% (2M)**. v06 station 32 went 4.9 -> 3.6 -> 1.2%: noise, not a fixed error.
    v05 RMS levels off near 1% (mean -0.45%), so 2M is the minimum for it, not a comfortable margin.
  - **Rule (user, 2026-11-04):** steps = max(min(300k, budget over all stations), min(2M, budget over the
    curvature-limited stations)) (`stage3_decks --kappa-max-sample 2000000`). On the validation set only
    v03/v05/v06 extend (about +22-36 min each); campaign estimate +1 to +2.3 days.
  - **Batch-means blocks (user, 2026-11-04):** every stage-3 set is sampled in 10 consecutive blocks
    (`--n-blocks 10`); `case_finish.sh` writes `targets_noise.json` (`scripts/block_noise.py`).
    - Exactness: the summed blocks reproduce the single-window targets to 8e-9 (v06, 123k values).
    - Calibration vs the 300k -> 1M change on v06: std(z) = 1.09 (log density ratio), 1.11 (Cp), 0.97
      (total Ch), 1.09 / 1.24 (incoming / outgoing coefficients), 1.49 (Cf), 1.36 (theta_r, 24% beyond 2
      sigma). Block sigma is right to within about 10-50%; it underestimates theta_r and Cf (possibly slow
      drift or block correlation), so keep a learned noise term on top of the fixed one.
    - Storage: 10 histogram outputs per set (about 0.1-0.3 GB per case at 300k); a 2M run also writes about
      4000 grid / surf dumps. Campaign: about 1M files and a few hundred GB on `$SCRATCH` (quota 20M files,
      100 TB).
  - **Excluded:** the 6 cases with unusable surfaces (`excluded_cases.txt`); 194 cases remain.
- **L29 Target gates: NaN-safe, noise-aware, rotational normalisation (2026-11-05, user go-ahead).**
  - **Problems in campaign v2:**
    - c014/c015 (tiny NACA at Kn ~3) had lee-side trailing-edge stations with no wall impacts; their surface
      values were 0/0, and the NaN spread through the peak normalisation into every target gate.
    - c001 (hot wall, Kn 3) failed q_rot at 1.4 sigma. Rotation opposed translation, so peak |Ch_total| was
      small and the percentages were inflated.
  - **Rule (`rot_check.compute` summary `gates`, `case_gates.target_checks`):**
    - A target gate value is the largest error, among the gated stations, whose station error exceeds 3 sigma
      of its batch-means noise (`targets_noise.json`; unknown sigma counts as significant). The raw maxima
      and the worst z are reported (`targets_*_raw`, `targets_*_worst_z`).
    - Stations without wall impacts are excluded and counted (`targets_no_wall_hit_stations`).
    - q_rot is % of max(peak |Ch_rot|, peak |Ch_total|). Peak |Ch_rot| alone inflated cold-wall cases
      (c010 0.9 -> 3.5%).
  - **Re-gated c001-c023** (old files kept as `gates_pre_l29.json`): 18 pass; 5 real failures remain.
    - c002: AERO-F stall at 2.25e-8.
    - c009: AERO-F negative pressure in the far field, then a crash; no CFD.
    - c008, c018: station dist/delta 4.6 / 5.4 at the NACA trailing edge, where delta jumps about 20x across
      a station at a curvature jump.
    - c011: Cp 3.3% at 6 sigma, on a curvature-limited station near a vertex.
- **L30 Kn range narrowed to 0.05–5; campaign v1 cancelled (2026-11-04, user decision, M24).**
  - **Campaign v1** (Kn 0.01–5, 194 cases, job 51073871): c000 (Kn 0.017) failed Cf at 6.2 % (24σ).
    - Cause: an under-resolved near-wall grid. Only 51 % of near-wall cells were below λ/2, because stage-2 sizing
      uses the p10 wall λ.
    - The case took 2 h 10 min, against about 30–60 min for transition cases.
  - **The validation set showed the same pattern:**
    - Cf error grows as near-wall resolution drops (v02 74 % → 2.4 %, v04 95 % → 1.6 %).
    - Below Kn 0.05 the NS error is mostly no-slip Cf; DSMC takes 1–5 h per case; bodies are 40–170 m.
  - **Decision:** the method targets transition flow, so sample Kn 0.05–5. The new design has 250 cases.
  - **v1 data** (c000 fail, c001 pass, c002 partial) is kept in `$SCRATCH/air_campaign_v1`.
  - **Open, unless low Kn is revisited:** size the refinement from the minimum wall λ.
- **L31 Campaign v2 operational fixes (2026-11-05 → 11-10).**
  - **`case_finish.sh` order (a72690c):** `block_noise.py` now runs before `rot_check.py` and `case_gates.py`.
    Before, the gates ran without σ and noise looked significant. c024–c029 were re-gated.
  - **Truncated SPARTA wall dump (c123, a037f2a):** one `surf.*.dump` had 307 of 512 rows and no header.
    `histo_surface_check.surf_window` now skips malformed dumps (majority element count). c123 was re-finished and
    passes. It is the first such file in about 40k dumps; report it to the user if more appear.
  - **Unusable geometry not caught by the SPARTA stub check (c095):** the AERO-F builder found it self-intersecting.
    For future draws, screen with the AERO-F curve preparation too.
  - The recurring C-blob shapes 1, 10, 13, 14 and 19 should leave the shape pool.
- **L32 First analysis of campaign v2 (2026-11-10; details in `campaign_v2_status_and_analysis.md` §6).**
  - **Tangent-sign convention:** coefficients odd in the tangential index flip sign across the stagnation point.
    With the flow-aligned sign (× sign(u_slip)) they become consistent.
    - Recommended for the training table: targets and signed inputs (O1, pending the user).
  - **Noise:** sampling noise is 0.1–0.6 % of the target variance.
  - **Predictability:** case-grouped CV gives held-out R² of 0.65–0.79 with kNN and 0.35–0.70 with linear ridge, so
    the targets are learnable and nonlinear.
  - **Inputs:** local loading (Cp, p_w, n_w) and curvature are the strongest single inputs; θ_r tracks Kn/Re.
- **L19 Documentation clean-up.** Update the stale statements in §1: README, PIPELINE, schema, and the
  `argon_cylinder*.md` and `config/cases` farfield/O-grid settings.
