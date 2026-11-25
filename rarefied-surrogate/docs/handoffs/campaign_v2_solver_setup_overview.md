# Campaign v2: solver setup overview (AERO-F and SPARTA)

A short, high-level summary of how the campaign v2 data were generated (written 2026-11-16). For status, the data map
and the failures, see `docs/handoffs/campaign_v2_status_and_analysis.md`. For the GP models trained on the data, see
`docs/handoffs/gp_final_models_report.md`. The rationale is in `docs/decisions/DECISIONS.md`:
- NS recipe: M3, M4, M14, M17, M21 and M22;
- DSMC stations and sampling: M6, M20, M22 and M23;
- campaign design: M24.

**If you are an agent on Sherlock:** read `/etc/agents/AGENTS.md` first, at the start of every session and after any
context compaction (Rule 12).

## The campaign
- **Design:** an optimized Latin hypercube over:
  - Mach 5–10;
  - altitude 80–120 km;
  - Kn 0.05–5 (log-uniform);
  - T_w 500–2500 K.
- **Shapes:** 8 families (ellipse, superellipse, fourier_blob, c_blob, biconvex, diamond, diamond_sharp, naca4).
- **Body size:** L = λ∞/Kn, so Kn and altitude are independent. T∞ and ρ∞ come from USSA 1976.
- **Gas:** non-reacting N₂/O₂ (0.79/0.21), rotation on, vibration off.
- **Size:** 250 cases (265 drawn, unusable geometries and surplus excluded).
  - Design files: `config/campaigns/air_m5-10_80-120km_kn0.05-5_tw500-2500/`.
- **Per case:** AERO-F, then SPARTA stages 1 → 2 → (2b) → 3, then targets and gates.
  - Scripts: `scripts/campaign_worker.sh` → `case_pipeline.sh` → `dsmc_chain.sh` → `case_finish.sh`.
  - Every case ran on 240 ranks (10 cfarhat nodes), about 56 min per case, about 9.8 days in total.
- **Result:** 215 pass and 35 fail. Most failures are station-level flags, and their data is usable.
- **Data:** `$SCRATCH/air_campaign_v2`.

## AERO-F (Navier–Stokes base solution)
- **Physics:** laminar, steady, compressible NS with no turbulence model.
  - The wall is isothermal and no-slip, because AERO-F has no working slip model.
  - Maxwell slip and the temperature jump are applied **after the solve**, in bounded form (M3 amendment):
    - u_slip = u_t at a distance λ from the wall;
    - T_jump = T at 2γ/(γ+1)·λ/Pr from the wall, minus T_w;
    - both probe distances are capped at 0.25 D.
  - The base Maxwellian is read at the wall node.
- **Gas:** a perfect gas matched to the DSMC air: γ 1.4, R 288.3 J/(kg·K), Prandtl 0.72 (`ConstantPrandtl`).
  - Viscosity is a two-constant Sutherland law **fitted per case** to the VSS air viscosity over [0.9 T∞, 1.05 T₀].
  - The fit is recorded in `case.json` (`sutherland_fit`).
- **Mesh:** graded unstructured gmsh, one cell thick (2D).
  - The mesh wall is the SPARTA polyline, matched to 1e-9 L.
  - Sizing follows continuous rules in L and Kn (M21):
    - farfield radius max(1.64, min(27.1 Kn, 25), 8 Kn) L;
    - far-field cell size max(0.05, Kn/20, farfield/160) L;
    - first cell from Re_L.
  - There is no solution-adaptive refinement, so the discretization bias stays consistent across cases.
  - The z-planes are `SlipFixed`, never `Symmetry` (M16).
- **Two-step solve** (templates `src/rarefied/aerof/templates/FluidFileABL{1,2}.tmpl`):
  1. **Step 1:** artificial-boundary-layer initial condition, first order, CflMax 25, Eps 1e-6, MaxIts 500.
  2. **Step 2:** restart from step 1, second order (run24 numerics):
     - Linear reconstruction with a frozen Venkatakrishnan limiter;
     - RotatedRiemann (HLLE) with precompute;
     - exact Jacobian, `FailSafe = AlwaysOn`;
     - **CflMax 100, Eps 1e-8, MaxIts 4000.**
  - **Residual reference:** both Eps values are relative to **step 1's initial residual**, because the restart keeps
    that reference. Step 2 stops at 1e-8 of step 1's initial residual, not at 1e-6 × 1e-8 = 1e-14.
    - Example, c039: step 1 goes 1.0 → 9.9e-7 (278 its). Step 2 jumps to 3.7e-5 when it switches to second order,
      then ends at 9.6e-9 (it 804).
- **Convergence (M17):** a clean residual at the tolerance **and** steady drag. The residual is density-weighted and
  blind to the near-vacuum base, so it isn't enough on its own.
- **Binary:** `/home/groups/cfarhat/bin/aerof2`.
- **Known limitation:** at Kn ≥ 0.1 the lee-side NS density drains to near-vacuum.
  - This is the converged answer of no-slip NS, not a numerical failure (M14).
  - Analyses keep stations with ρ_DSMC/ρ_NS < 10.

## SPARTA (DSMC reference)
- **Model:**
  - 2D; inflow from the xlo, ylo and yhi faces (`fix emit/face`);
  - VSS collisions (`air.vss`) with smooth rotational exchange, `vibrate no`;
  - fully diffuse wall at T_w (accommodation 1.0);
  - cell-volume particle weighting;
  - RCB load balancing every 1000 steps.
- **Binary:** `$HOME/sparta-20Jan2025/src/spa_mpi`.
- **Stages** (`scripts/dsmc_chain.sh`, resumable):
  1. **Stage 1, coarse transient:** uniform base grid plus nested refinement boxes around the body, about 4000
     steps.
     - Writes time-averaged grid fields (n, T, u, λ, τ, Kn_cell) and surface and force output.
  2. **Stage 2, adapted grid** (`scripts/stage2_decks.py`, `rarefied.sparta.stage2`):
     - Refinement depth comes from the 10th-percentile λ in a near-wall band of the stage-1 fields.
     - The refinement is applied by region and wall distance, fixed in advance (no cell-by-cell, value-driven
       adaptation).
     - dt2 = min(dt1, 0.5 τ_ref, cell-transit limit).
     - At high Kn this can be 0 levels.
  3. **Stage 2b, refill (optional):** reruns stage 2 with fnum/f (f a power of 2) when the emptiest station would
     otherwise be particle-starved.
  4. **Stage 3, sampling** on station set `stage3_00_thin`:
     - **Station thickness:** δ = min(0.25 λ_wall, 0.01 L). On curved walls δ ≤ 0.2/κ as well; those stations are
       flagged `kappa_limited`. Sharp vertices keep corner stations.
     - **dt:** δ_min/(3 c̄_w).
     - **Histograms:** one per species (N₂, O₂), combined mass-weighted afterwards (M18).
       - Velocity grid: ±8000 m/s with 160 bins per axis, in the station frame (t, n, z), the same for every case
         (M20).
       - Rotational energy: flux-weighted moments and an e_rot histogram per half.
     - **Length:** usually min(300k, budget) steps, extended up to 2M when curvature-limited stations need more
       samples (M23).
     - **Noise:** sampled in 10 batch-means blocks. Their sum is the target and their spread gives σ
       (`targets_noise.json`).

## How the two are coupled into targets
- **Shared stations:** CFD data are extracted inside the same DSMC-defined stations. The slip-corrected CFD wall
  state gives the reference Maxwellian.
- **Targets:** the DSMC distribution is expanded in Hermite polynomials.
  - Modality B is the half-range form: the incoming half about the CFD half-Maxwellian, the outgoing half about the
    wall Maxwellian.
  - `v1_K4` is the expansion used.
  - Also stored: log(ρ_DSMC/ρ_NS) and θ_r = (T_rot,in − T_cfd)/T_cfd.
- **Surrogate:** 12 GPs (density ratio, θ_r and the 10 flux-relevant coefficients).
  - Cp/Cf/Ch are rebuilt with a diffuse-wall closure (Γ_out = Γ_in, q_rot = Γ_in k (T_cfd(1+θ_r) − T_w)).

## GP inputs (the 18 shared inputs)
- **Source of truth:** the `INPUTS` dict in `scripts/gp_train.py`. `gp_final_models_report.md` names these only
  through its ARD ranking.
- **Selection:** one representative per |Spearman| ≥ 0.9 redundancy group of the 27 `station_table` inputs.
- **Shared:** all 12 GPs use the same list.
- **Standardised:** after the transform below, each input is z-scored with the training-set statistics.
- **Flow-aligned:** the tangential-flow inputs (`SIGNED` in `gp_train.py`) are multiplied by sign(u_slip), so + means
  "in the local flow direction". This makes `u_slip_U` effectively |u_slip|/U.
- **Mirrored:** `geo_theta_c` enters as its absolute value, because the two sides of the body mirror each other.

| group | input | transform | meaning |
|---|---|---|---|
| windward loading | `n_w_ninf` | log10 | wall gas density n_w/n∞ (stands in for α, n_x, p_w, p_probe, Cp) |
| freestream | `Re_D` | log10 | Reynolds number (filled from the manifest's `Re_L`; stands in for Kn∞, ρ = −0.99) |
| | `M_inf` | — | Mach number |
| thermal | `T_gas_Tinf` | — | wall gas temperature T_w + T_jump, over T∞ (stands in for T_w/T∞) |
| | `T_jump_Tinf` | — | temperature jump / T∞ |
| | `dTdn_L_Tinf` | asinh | wall-normal temperature gradient · L/T∞ |
| | `Ch_cfd` | asinh | NS wall heat-flux coefficient |
| geometry | `geo_kappa_L` | asinh | local curvature κL (negative on concave walls; see the next section) |
| | `geo_theta_c` | — | \|angle about the centroid\| (0 = facing upstream) |
| | `geo_r_c_L` | — | distance from the centroid / L |
| rarefaction | `lam_w_L` | log10 | wall mean free path / L |
| | `Kn_GLL` | log10 | gradient-length local Knudsen number |
| normal gradients | `drhodn_L_rhoinf` | asinh | wall-normal density gradient · L/ρ∞ |
| tangential flow (flow-aligned) | `u_slip_U` | — | slip velocity / U |
| | `Cf_cfd` | asinh | NS wall shear coefficient |
| | `dutdn_L_U` | asinh | wall-normal gradient of tangential velocity · L/U |
| | `dpds_L_rhoU2` | asinh | along-wall pressure gradient · L/(ρU²) |
| | `dTds_L_Tinf` | asinh | along-wall temperature gradient · L/T∞ |

- **Not final:** ARD puts ∂u_t/∂n, ∂T/∂s, ∂T/∂n and ∂ρ/∂n at the bottom for both models, so they are candidates to
  drop. The final subset is a user decision.

## Sharp edges: how they are treated
- **Definition:** a wall vertex is "sharp" when the polyline turns by more than **30°** there (`sharp_deg`, in
  `rarefied.sparta.stations`).
  - In campaign v2, only **diamond_sharp** has such vertices: 29 cases, 2 corner stations each (leading and trailing
    edge), with turns of about 160–170°.
  - The other families have only rounded edges at the polyline resolution, with a turn of a few degrees per vertex:
    the regular diamond, the biconvex edges and the NACA trailing edge.
- **Stations:** each sharp vertex gets its own **corner station** spanning ≥ 2δ on each side (flag `corner`).
  - The station frame is the vertex bisector.
  - No other station's slab may span a sharp vertex.
- **Curvature limit on δ:** this limit (δ ≤ 0.2/κ, `wall_curvature`) **ignores sharp vertices**: they contribute
  κ = 0, since a true corner has no finite radius.
  - Rounded edges are curvature-limited; the regular diamond, for example, has a tight fillet at κL ≈ 700–800.
- **GP input `geo_kappa_L`:** a Taubin circle fit through the station's wall vertices (`geometry/local.local_features`)
  times L.
  - **On the campaign's corner stations it is ≈ 0** (|κL| ≤ 1.5e-10 in all 58). Two straight arms meeting at a 9–18°
    interior angle are nearly collinear for the fit, so R → ∞ and κ → 0.
  - This is an artifact of the fit, not a deliberate convention. A blunter corner (e.g. 90° interior) would get a
    finite κL that depends on the station's length.
  - Sharp corners are therefore not marked as high-curvature. The only thing distinguishing them is the
    `corner`/`diag_corner` flag, which is **not** a GP input.
- **Gates:** corner stations are excluded (Cp is checked over non-corner windward stations).
- **GP:** corner stations are **not filtered** from GP training or scoring.
  - The diffuse-wall closure fails at a vertex: a station spanning two faces with different normals.
  - Even the oracle (true coefficients) misses Cp by up to 53 % of peak there. 13 of the 15 held-out stations with
    errors above 5 % are corner stations (`gp_final_models_report.md` §2).
- **Status:** the corner convention is provisional (readiness doc). For the paper, flag or exclude corner stations.
