# Campaign v2: status, data map, conventions and first analysis (start here)

Last updated **2026-11-15: campaign COMPLETE** (status §1 and failures §5 are final; the analysis in §6 is from 11-10 on 114 cases). This is the entry point for a new session working on campaign v2 data:
- running status;
- where every file is and how to load it;
- the conventions you need to read the targets correctly;
- the failure taxonomy;
- what the first analysis found;
- what is still open.

Background and the full history: `docs/handoffs/data_generation_readiness.md`, loose ends L1–L32 in §5. Decisions:
`docs/decisions/DECISIONS.md`, M18–M24. Solver setups (AERO-F and SPARTA) at a glance:
`docs/handoffs/campaign_v2_solver_setup_overview.md`.

**If you are an agent on Sherlock:** read `/etc/agents/AGENTS.md` first, at the start of every session and after any
context compaction (Rule 12; memory and this file are not substitutes).
- Run `hostname` and check `$SLURM_JOB_ID`.
- Login nodes are for light work only. Re-processing raw histograms or fitting models goes in `sh_dev` or a Slurm job.
- Every job needs an explicit time limit; use `-p cfarhat`, whole nodes (`--nodes=N --ntasks-per-node=24`).
- Heavy campaign runs use 240 ranks / 10 nodes, one such job at a time.
- Wait at least 60 s between status checks; no polling loops.
- `$SCRATCH` is purged after 90 days of no modification. It must never hold the only copy (archive to Oak).
- The user decides any contact with SRCC; draft only.

---

## 1. Status: complete (2026-11-15 06:13)

**All 250 cases have run.** **215 pass, 35 fail** the gates (§5); most failures are flags with usable data.

**Jobs:**
- 51099144: 2026-11-04 11:47 → 11-11 11:47, time limit, 161 cases.
- 51969711: 2026-11-11 15:12 → 11-15 06:13, 3 d 15 h, finished.
- About 9.8 days of 10-node (240-rank) allocation in total, about 56 min per case.

**Data:** 8,314 stations in the 215 passing cases.
- 7,178 have usable incoming-half targets with density ratio < 10 (the analysis filter, §4).
- Most flag-only failures (§5) add usable stations too.

**Storage:**
- **1.7 TB in `$SCRATCH/air_campaign_v2`** (about 6.8 GB per case).
- `$SCRATCH` overall: 7.3 TB of 100 TB, 1.4M of 20M files.
- **Archived to Oak (2026-11-25, job 53693406):** `$OAK/kofib/DSMC-GPR/rarefied-surrogate/air_campaign_v2/`. Layout, contents of each tier and how to restore are in `docs/archive/campaign_v2_oak.md`. `$SCRATCH` purges files 90 days after their last modification (early February 2027 for the oldest), after which Oak is the only copy.
  - Must keep: the stage-3 histograms (all blocks), `targets*.json`, `cfd_stations.json`, `targets_noise.json`,
    `rot_test.json`, `gates.json`, `ledger.json`.
  - Worth keeping: the SPARTA stage-2/2b restarts, the AERO-F `.exo` or xpost files and restart.

**Reruns, if wanted:** `scripts/campaign_worker.sh` (via `campaign_v2.sbatch`) skips finished cases.
- Its skip rule needs `gates.json` and `aerof_done`, so it re-attempts c009, c095 and c241.

**Older roots** (not part of v2):
- `$SCRATCH/air_campaign_v1`: cancelled Kn 0.01–5 run; c000 failed, c001 passed, c002 partial.
- `$SCRATCH/air_validation_v1_240`: the 11 validation cases, final recipe.

## 2. Design and recipe in effect

**Design:** `config/campaigns/air_m5-10_80-120km_kn0.05-5_tw500-2500/` (DECISIONS M24).
- `manifest.csv`: 265 drawn, one row per case with all inputs.
- `campaign.json`: ranges, seed 20261104, sizing rules.
- `excluded_cases.txt`: 6 unusable geometries and 9 surplus, so 250 cases run.
  - c095 also turned out unusable: the AERO-F builder found it self-intersecting. 249 effective cases.
- Optimized Latin hypercube: Mach 5–10; altitude 80–120 km; **Kn 0.05–5 log-uniform**; T_w 500–2500 K.
- Non-reacting N₂/O₂ air (0.79/0.21).
- Body size L = λ∞/Kn, so **Kn and altitude are independent**. T∞ and ρ∞ follow from altitude (USSA 1976) and are
  not independent inputs.

**Recipe:** `scripts/campaign_worker.sh`, then `case_pipeline.sh`, then `dsmc_chain.sh`, then `case_finish.sh`.
1. **AERO-F:** two-step ABL decks; step 2 at CflMax 100 to **Eps 1e-8** (M22).
2. **SPARTA stages 1, 2, (2b) and 3.** Stage 3 on station set `stage3_00_thin`:
   - δ = min(0.25 λ_wall, 0.01 L), **limited to δ ≤ 0.2/κ** on curved walls (M22). Those stations are flagged
     `kappa_limited`.
   - Sampling is min(300k, budget) steps, **extended up to 2M** when the curvature-limited stations are starved
     (M23).
   - Per-species histograms (N₂, O₂) with rotational-energy moments, ±8000 m/s and 160 bins (M20), in **10
     batch-means blocks** (M23).
3. **Targets and gates** (`case_finish.sh`): `case_targets.py`, `plot_stations.py`, `block_noise.py`, `rot_check.py`,
   `case_gates.py`.
   - The gates are noise-aware (fail only above the limit and above 3σ), NaN-safe, with q_rot normalised by
     max(peak |Ch_rot|, peak |Ch_total|) (L29).

## 3. Where the data is (`R = $SCRATCH/air_campaign_v2`)

| what | path |
|---|---|
| **inputs, one row per case** | the manifest above (also `R/sparta/<case>/case.json` → `row`) |
| **status and gate values per case** | `R/ledger.json`: `{case: {status: pass/fail/queued/running, gates: {...}, errors, ...}}` |
| **DSMC targets per station** | `R/aerof/<case>/targets.json` |
| **CFD inputs and features per station** | `R/aerof/<case>/cfd_stations.json` |
| per-station noise variances | `R/aerof/<case>/targets_noise.json` |
| per-station Cp/Cf/Ch checks, flags, σ | `R/aerof/<case>/rot_test.json` (`windward`, `corner`, `kappa_limited`, `no_wall_hits`, `sigma_*`) |
| this case's gates | `R/aerof/<case>/gates.json` |
| AERO-F fields | `R/aerof/<case>/simulations/<case>/postpro/*.xpost`, `<case>.exo` |
| raw histograms | `R/sparta/<case>/out/stage3_00_thin/hist_{N2,O2}.<step>.bin` (10 blocks, `block_steps` in `stations.json`) |
| station geometry | `R/sparta/<case>/out/stage3_00_thin/stations.json` (segments, δ, frames, flags, validation), `stations.png` |
| SPARTA wall dumps | `R/sparta/<case>/out/stage3_00_thin/surf.*.dump`, `forces.dat` |
| figures made so far | `R/figures/*.svg` |

**`targets.json` layout:** one entry per station.
- `station`, `density_ratio` (= ρ_dsmc/ρ_cfd), `log_density_ratio`, `ref` (`u_slip`, `T_cfd`, `T_wall`).
- `A[key]`: modality A, full-range expansion about the CFD Maxwellian.
  - `coef`: the shape, with c₀₀₀ = 1.
  - `coef_abs`: density-absolute (ratio × shape).
- `B[key]`: modality B, half range.
  - `coef_in` / `coef_in_abs`: incoming half (v_n < 0), about the CFD half-Maxwellian.
  - `coef_out` / `coef_out_abs`: outgoing half, about the wall Maxwellian.
  - `w_in`, `w_out`, and `moments` (the Cp/Cf/Ch inputs the coefficients reproduce).
- `key` = `v{1,2}_K{3,4,5}`: variance scale 1 or 2, and K Hermite terms per axis. **The analysis so far uses `v1_K4`.**
- `rot`: `theta_r`, `T_rot_in`, `q_rot`, `Gamma_in`, …
- `hist_moments`: the moments computed directly from the histogram.
- Index convention: `c[i][j][k]` = (tangential, normal, spanwise) order. a₁₀₀ = `c[1][0][0]`, a₀₂₀ = `c[0][2][0]`.

**Post-processing code** (`src/rarefied/` unless noted):
- `io/histo_stations.py`: `read`, `add` (sums blocks), `dense`, `centers`, `edge_fraction`.
- `moments/mixture.py`: `Stations(out_dir, meta, case_dir, block=None)`. Species and blocks combined; `.station()`
  and `.internal()`.
- `moments/half_range.py`: `fit_full`, `fit_half`, `half_fluxes`.
- `moments/targets.py`: `build(sparta_case, cfd_json, station_set, block=None)`.
- `reconstruct/flux.py`: the fast moment functions, `q_rot_from_theta`, `q_wall_total`.
- `aerof/stations.py`: `extract`, `wall_node_features`, `station_features`.
- `features/station_table.py`: `case_rows(case, row, cfd, targets, L)` returns training rows with the 27
  nondimensional `INPUTS`. The manifest has `Re_L`, not `Re_D`: set `row.setdefault("Re_D", row["Re_L"])`.

**Loading pattern** (as in `scripts/plot_flow_aligned.py`):
```python
import json, os
R = os.path.expandvars("$SCRATCH/air_campaign_v2")
ledger = json.load(open(R + "/ledger.json"))
for case, e in ledger.items():
    if e["status"] != "pass":
        continue
    targets = json.load(open(f"{R}/aerof/{case}/targets.json"))["stations"]
    cfd = {s["station"]: s for s in json.load(open(f"{R}/aerof/{case}/cfd_stations.json"))["stations"]}
    for st in targets:
        c = st["B"]["v1_K4"]["coef_in_abs"]          # None for near-empty wake stations
        if c is None or st["density_ratio"] >= 10:  # see conventions below
            continue
        sign = 1.0 if st["ref"]["u_slip"] >= 0 else -1.0   # flow-aligned sign
        a100 = sign * c[1][0][0]
```

## 4. Conventions and caveats you must know

1. **Station tangent direction.** Each station's tangent runs the same way around the body, so on opposite sides of
   the stagnation point the flow runs along or against it.
   - Coefficients odd in the tangential index (a₁₀₀, a₃₀₀, …) therefore flip sign across stagnation. Against
     case-level variables they look like random scatter around 0.
   - **Use the flow-aligned sign:** multiply by sign(u_slip), from `ref.u_slip` or the CFD `u_slip`.
   - The same applies to signed tangential inputs: u_slip/U, ∂u_t/∂n, ∂p/∂s, ∂T/∂s.
   - Not yet in `station_table.py` (open item O1).
2. **Lee-side, near-vacuum stations.** The CFD base density is almost zero there, so the density ratio reaches up to
   about 5×10⁵ and the `_abs` coefficients blow up (L6, open).
   - Every analysis so far filters to `density_ratio < 10`: 3,794 of about 4,430 stations in the 114 passing cases.
   - Alternatively use the shape coefficients (`coef_in`) plus `log_density_ratio`.
3. **Each station is one value:** the full sampling window, the sum of the 10 blocks. The blocks only give σ.
   - Sampling noise is **0.1–0.6 %** of each target's variance across stations, so the scatter is physics, not noise.
4. **Flags in `rot_test.json`:**
   - `windward`;
   - `corner` (sharp vertices, provisional convention);
   - `kappa_limited` (thin stations on curved walls, noisier, more samples);
   - `no_wall_hits` (stations with no wall impacts; surface values undefined).
5. **Gate pass ≠ every station good, and fail ≠ every station bad.** Most failures are flags on a few stations
   (§5). Filter at station level for analysis.

## 5. Failure taxonomy (final: 35 of 250)

| group | cases | data usable? |
|---|---|---|
| AERO-F step-2 residual stall (plateau 1.1e-8–1.8e-7, drag steady) | c002, c031, c047, c097, c105, c159, c251 | yes |
| DSMC drag drift over the sampling window marginal (2.15 % vs 2 %) | c200 | yes |
| AERO-F drag still settling (0.02 %) | c072 | yes |
| gate noise false alarm (3.1–3.4 σ) | c050, c133, c176 (Cp 3.4 %, 3.1 σ) | yes |
| near-zero total Ch (hot wall, rotation cancels translation) | c080 | yes; the gate normalisation is wrong |
| NACA trailing-edge δ jump at a curvature jump (dist/δ 4.6–7.5) | c008, c018, c049, c110, c115, c141, c232 | yes, except the trailing-edge stations |
| real heat-flux bias, low Kn (≤ 0.1) and/or hot walls (total Ch 5.1–14.6 %, 12–64 σ) | c035, c036, c139, c182, c211, c252; c121 (10 %, not yet checked) | exclude or flag Ch-sensitive use |
| real rotational-flux bias (q_rot 5.3–6.0 %, 35–40 σ), C-blobs near Kn 0.08–0.09 | c211 (also total Ch), c234 | exclude or flag Ch-sensitive use |
| marginal station geometry (coverage 0.968 vs 0.97; dist/δ 1.03 vs 1.02) | c142, c144 (C-blobs) | yes |
| Cp bias near a vertex (sharp diamonds, 3.2–3.3 %, 5–6 σ) | c011, c034 | yes, except a few stations |
| AERO-F crash (negative pressure in the far field; c241: negative density after reconstruction) | c009, c241 | no CFD, so no targets |
| unusable geometry, never ran | c095 | — |

c123 had a truncated `surf.*.dump`. It was fixed (`histo_surface_check.surf_window` now skips malformed dumps),
re-finished and passes.

## 6. First analysis (2026-11-10, 114 passing cases)

**Single-variable plots** (`R/figures`; scripts `scripts/plot_*.py`):
- **Raw against Mach, Kn, T_w and altitude,** the coefficients look random. That's mostly the tangent-sign issue
  above, plus the fact that targets are driven by local station state, not case-level variables.
- **Flow-aligned a₁₀₀** is a consistent 0–0.6. The incoming gas moves faster along the wall than the CFD slip.
  - ≈ 0 on tightly curved noses; rises at R/L 0.1–10; 0.3–0.6 on flat faces.
- **a₂₀₀** collapses to about 0 for κL > 10 (tight noses) and is broadest at moderate curvature. Some of this may be
  the thinner curvature-limited stations.
- **θ_r** is mostly −0.25 to −0.85 (rotation lags translation). It drifts down with Kn, but the within-case spread
  is about the size of the trend.
- **a₀₂₀** is flat in Mach and Kn.

**Feature screen** (`scripts/feature_screen.py`):
- **PCA of the 27 inputs:** 10 components cover 90 % of the variance.
  - PC1 is windward loading (n_w, p_w, Cp, incidence).
  - PC2 is tangential flow (u_slip, τ_w, ∂u/∂n, ∂p/∂s).
  - PC3 is thermal (∂T/∂n, T_jump, T_w/T∞).
  - PC4 is rarefaction (Kn, Re, Kn_GLL).
- **|Spearman|:**
  - Local loading (Cp, p_w, n_w) and curvature dominate: a₂₀₀ is −0.53 with κL.
  - θ_r is −0.53 with Kn.
  - a₀₂₀ is weak.

**Predictability** (`scripts/quick_cv.py`):
- Case-grouped 5-fold CV, flow-aligned inputs and targets, 1 % tails trimmed.
- Held-out R²:

  | target | ridge | kNN (k = 10) |
  |---|---|---|
  | a₀₀₀ | 0.41 | 0.67 |
  | a₁₀₀ | 0.40 | 0.65 |
  | a₂₀₀ | 0.47 | 0.73 |
  | a₃₀₀ | 0.44 | 0.72 |
  | a₀₂₀ | 0.35 | 0.65 |
  | log density ratio | 0.70 | 0.79 |
  | θ_r | 0.70 | 0.79 |

- **The targets are learnable and nonlinear.** A tuned GP with per-input length scales and fixed block noise should
  do better. The next check is accuracy in the reconstructed Cp/Cf/Ch.

## 7. Open items

**Decisions waiting on the user:**
- **O1:** flow-aligned sign convention for the odd-tangential targets and signed inputs, in `station_table.py`.
  Recommended; no reruns.
- **O2:** gate refinements, flags only.
  - Threshold 4 σ instead of 3 σ: with about 40 stations per case, 3 σ gives about 10 % false alarms per case.
  - total Ch normalised by the largest flux peak (c080, c121?).
  - Accept "plateaued and drag steady" AERO-F runs.
- **O3:** δ smoothing at curvature jumps (NACA trailing edge, 6 cases, about 1 in 3 NACA cases). Test on one case,
  then rerun stage 3 for the affected cases.
- **O4:** AERO-F robustness: an early-stop exit for stalled step 2; rerun c009 and c241 at lower CFL.
- **O5:** analyse the total-Ch bias at low Kn and on hot walls (c035, c036, c139, c121), from existing data.
- **O6:** (done 2026-11-25) archived to Oak, tiers 1 + 2; see `docs/archive/campaign_v2_oak.md`.
- **O7:** (done) the campaign is complete.

**Next analysis steps:**
- GP pilot: about 10 nondimensional flow-aligned inputs, ARD, fixed noise from `targets_noise.json` plus a learned
  nugget, case-grouped CV.
- Report coefficient R² and reconstructed Cp/Cf/Ch error.
- Learning curve over the number of cases, to decide whether more cases help.

**Still-open loose ends from the readiness doc:**
- L6: lee-side base density.
- L13: lee-side statistics.
- L17: the wall-gradient (dn) study and the train/test split.
- L19: docs clean-up.
- Sharp-vertex corner convention: provisional.
