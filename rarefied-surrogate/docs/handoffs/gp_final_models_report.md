# Final GP surrogate models: held-out results (2026-11-15)

These are the models for the publication results, trained on the **completed campaign v2**: 215 passing cases,
`docs/handoffs/campaign_v2_status_and_analysis.md`.

**If you are an agent on Sherlock:** read `/etc/agents/AGENTS.md` first, at the start of every session and after any
context compaction (Rule 12).

## Slide summary: wall-flux error, Navier–Stokes vs the GP corrector

**Metric.** For each held-out station and each wall quantity q ∈ {C_p, C_f, C_h}:

  error = |q_model − q_DSMC| / max over the case's stations of |q_DSMC| × 100 %

- **Reference (DSMC):** the moments of the DSMC station histogram.
- **NS:** the uncorrected AERO-F wall value.
- **GP:** the 12 GP predictions put through the diffuse-wall closure (§2).
- **Normalisation:** by the peak magnitude of that quantity on that body, so a value reads as "% of the peak load".
- **Reported:** the median and 90th percentile over all held-out stations.
- **Held out:** whole cases, never seen in training. Lee-side stations with ρ_DSMC/ρ_NS ≥ 10 are excluded.

**All shape families** (51 held-out cases, 1,712 stations):

| quantity | NS median | GP median | improvement | NS 90th pct | GP 90th pct | improvement |
|---|---|---|---|---|---|---|
| C_p | 7.7 % | 0.47 % | 16× | 59 % | 3.2 % | 19× |
| C_f | 81 % | 1.3 % | 63× | 353 % | 6.2 % | 57× |
| C_h | 41 % | 0.74 % | 55× | 376 % | 10 % | 37× |

**Smooth families only** (ellipse, fourier_blob, superellipse, c_blob; 24 held-out cases, 646 stations):

| quantity | NS median | GP median | improvement | NS 90th pct | GP 90th pct | improvement |
|---|---|---|---|---|---|---|
| C_p | 5.9 % | 0.47 % | 13× | 32 % | 3.2 % | 10× |
| C_f | 64 % | 1.2 % | 52× | 183 % | 6.6 % | 28× |
| C_h | 35 % | 1.0 % | 35× | 110 % | 12 % | 9× |

**Same data as R²** (1 = perfect; negative = worse than predicting the mean):

| | C_p | C_f | C_h |
|---|---|---|---|
| NS, all families | −6.3 | −91 | −81 |
| GP, all families | 0.976 | 0.982 | 0.955 |
| NS, smooth only | 0.70 | −5.4 | −1.7 |
| GP, smooth only | 0.991 | 0.983 | 0.992 |

**Footnotes for the slide:**
- Improvement = NS error / GP error.
- The GP's 95 % band contains the DSMC value at 93–99 % of stations.
- The oracle (the true coefficients through the same closure) is at most 0.1 % median error. Almost all the
  remaining error is therefore in learning the coefficients, not in the closure.
- The 90th-percentile C_h is inflated on hot walls, where total C_h is near zero (the denominator is small).

## Slide summary: computational cost

**Measured cost per case.** All 215 passing cases; times from the solver logs; every solver run on 240 cores
(10 cfarhat nodes).

| | median wall time | median cost per case | range of cost | campaign total |
|---|---|---|---|---|
| Navier–Stokes (AERO-F, steps 1 + 2) | 24 min | 97 core-h | 38–523 core-h | 23,300 core-h |
| DSMC (SPARTA, all stages) | 25 min | 99 core-h | 19–1,034 core-h | 23,700 core-h |
| **GP correction** (12 GPs, one body, about 36 stations) | **1.3 s on 1 core** | **≈ 4 × 10⁻⁴ core-h** | 36 ms without the uncertainty band | — |

**Claim for the slide or paper:**

> Given a Navier–Stokes solution, the GP corrector recovers DSMC-accurate wall fluxes (median error 0.5 % C_p,
> 1.3 % C_f, 0.7 % C_h, against 8 %, 81 % and 41 % for NS) in about one core-second per body, roughly one millionth
> of the cost of a DSMC solve (about 100 core-hours).

How the numbers were measured:
- **NS:** AERO-F `Total Simulation` time (max over ranks) for step 1 + step 2, from `log_step{1,2}.out`, × 240
  ranks.
- **DSMC:** the sum of SPARTA's `Loop time ... on P procs` × P over all stages (1, 2, 2b, 3), from the `log.stage*`
  files. Stage-3 sampling dominates: in c039, 1,112 of 1,161 s.
- **GP:** measured on one cfarhat core with a single thread, for the 12 `final_all` models (5,345 training stations
  each). Includes the predictive mean and variance at 36 stations; mean only is 36 ms. The diffuse-wall closure on
  top costs microseconds.
  - There is a one-time setup after training of about 165 s on one core, to build the cached factorisation of
    each model.
  - Holding all 12 caches at once needs more than 16 GB of memory.

**Caveats (do not claim more than this):**
- **NS + GP is not cheaper than DSMC in this campaign;** the two solvers cost about the same, 0.9× median
  DSMC / NS.
  - The DSMC is cheap here: 2D, Kn ≥ 0.05. DSMC cost grows quickly at low Kn and in 3D. Already for Kn < 0.2 the
    DSMC costs 1.6× NS (median).
  - The NS solves were run conservatively: cold start to 1e-8, a 25 L far field at Kn of order 1, 240 cores for
    every case.
- **The speed-up is in the correction step,** the part that replaces DSMC.
  - In a coupled fluid–structure–thermal loop, each coupling step needs a warm-started NS update plus the GP,
    instead of a new DSMC solve with its long sampling run.
  - Warm-started NS step costs have not been measured yet. Quote a coupled-loop speed-up only after the coupling
    runs.

**Cost by Kn** (median core-hours per case):

| Kn | cases | NS | DSMC | DSMC / NS |
|---|---|---|---|---|
| 0.05–0.2 | 59 | 66 | 100 | 1.6 |
| 0.2–1 | 77 | 102 | 99 | 0.8 |
| 1–5 | 79 | 114 | 106 | 0.9 |

## Setup
**Code:**
- `scripts/gp_train.py`: training.
- `scripts/gp_fluxes.py`: Cp / Cf / Ch reconstruction.
- `scripts/figures/fig_gp_parity.py` and `scripts/figures/fig_gp_surface_fluxes.py`: figures.

**Environment:**
- `source env_gp.sh`: env.sh plus `py-pytorch/2.4.1_py312`; gpytorch 1.15.2 is in the rarefied venv.
- Jobs run on `-p cfarhat`.

**Targets** (12 independent exact GPs, factored form, DECISIONS M11):
- log(ρ_DSMC/ρ_NS);
- θ_r;
- the 10 B-incoming v1_K4 shape coefficients that enter the wall fluxes: a₀₀₀, a₁₀₀, a₁₁₀, a₂₀₀, a₂₁₀, a₀₁₀, a₀₂₀,
  a₀₃₀, a₀₀₂ and a₀₁₂ (the other 54 contribute exactly zero).
- a₁₀₀ and a₁₁₀ are flow-aligned (× sign(u_slip)).

**Inputs:** 18 shared inputs, one per |Spearman| ≥ 0.9 redundancy group of the 27 `station_table` inputs. The signed
tangential ones are flow-aligned and |θ_c| is used.

**Transforms:**
- log10: Re, n_w/n∞, λ_w/L and Kn_GLL;
- asinh: signed heavy-tailed inputs;
- then z-scored using the training statistics.

**Model:** constant mean, scaled RBF kernel with ARD, Gaussian likelihood with a noise floor of 1e-2 (standardised).
Trained with Adam: 200 iterations, learning rate 0.1, exact Cholesky.

**Data:**
- Stations with density ratio < 10 and a usable incoming target.
- The 1 % target tails are trimmed from training only; every held-out station is scored.

**Split:** a case is held out if `crc32(name) % 5 == 0`. That is about 20 % of cases, and the split is stable as cases
are added and the same across family sets.

**Flux closure** (`gp_fluxes.py`):
- incoming half from the coefficients;
- outgoing half from the diffuse wall at T_w, with Γ_out = Γ_in;
- q_rot = Γ_in k (T_cfd(1 + θ_r) − T_w).

**Comparisons:**
- **Oracle:** the true coefficients put through the same closure.
- **GP band:** 400 independent Monte Carlo draws; correlations between targets are ignored.

| run | tag | families | cases | held out | held-out stations |
|---|---|---|---|---|---|
| all families | `final_all` | 8 | 215 | 51 | 1,712 |
| smooth only | `final_smooth4` | ellipse, fourier_blob, superellipse, c_blob | 105 | 24 | 646 |

**Results:** `$SCRATCH/air_campaign_v2/gp/<tag>/`; the permanent copy is in `campaign.tar` on Oak, see `docs/archive/campaign_v2_oak.md`. It holds:
- `<target>_gp.pt`;
- `test_predictions.npz` and `summary.json`;
- `fluxes/fluxes.npz` and `fluxes/summary.json`.

**Logs:** `gp/logs/`. Wall times:
- `final_all` 1 h 55 min (24 cores);
- `final_smooth4` 25 min (12 cores);
- flux reconstruction under 1 min.

## 1. Held-out coefficient accuracy

| target | all: R² | all: 95 % coverage | smooth4: R² | smooth4: 95 % coverage |
|---|---|---|---|---|
| log density ratio | 0.899 | 90.0 % | 0.964 | 94.3 % |
| θ_r | 0.832 | 93.8 % | 0.972 | 96.9 % |
| a₀₀₀ | 0.819 | 90.2 % | 0.906 | 94.4 % |
| a₁₀₀ | 0.920 | 89.3 % | 0.936 | 95.5 % |
| a₁₁₀ | 0.939 | 90.5 % | 0.961 | 95.0 % |
| a₂₀₀ | 0.914 | 89.7 % | 0.940 | 93.8 % |
| a₂₁₀ | 0.892 | 89.9 % | 0.926 | 93.8 % |
| a₀₁₀ | 0.844 | 92.9 % | 0.978 | 97.7 % |
| a₀₂₀ | 0.705 | 93.2 % | 0.967 | 95.8 % |
| a₀₃₀ | 0.884 | 96.0 % | 0.961 | 97.2 % |
| a₀₀₂ | 0.868 | 87.4 % | 0.970 | 95.0 % |
| a₀₁₂ | 0.758 | 88.1 % | 0.947 | 95.2 % |

- **Train R² is 0.996–0.998 throughout,** and the learned noise sits on the 1e-2 floor in every model.
- **The smooth-only model** is accurate and well calibrated: 94–98 % coverage.
- **The all-family model** is weaker and slightly overconfident (87–96 %). One noise level and one kernel serve every
  family.
- **Weak spots in the all-family model, by family (R²):**
  - sharp diamonds: a₀₁₀ 0.32, a₀₂₀ 0.18, a₀₁₂ 0.19;
  - naca4: θ_r 0.32;
  - c_blob: a₀₃₀ −0.04, a₂₁₀ 0.30.
- **c_blob is the weakest smooth family in both models.** In the smooth model: a₀₀₀ 0.58, a₀₃₀ 0.49, a₂₁₀ 0.57.

**ARD ranking** (mean rank over the 12 targets; a shorter length scale means a more relevant input):
- **All families:**
  - n_w/n∞ 1.0;
  - |u_slip| 3.8, Kn_GLL 4.7, λ_w/L 5.0, κL 5.4, |θ_c| 5.6, Cf 6.3;
  - r_c/L 8.8, Ch_cfd 10.8, T_gas 10.9, T_jump 11.2, ∂p/∂s 11.3, Mach 11.9, Re 12.2;
  - ∂u_t/∂n 13.8, ∂T/∂s 15.8, ∂T/∂n 15.8, ∂ρ/∂n 16.8.
- **Smooth only:**
  - n_w/n∞ 1.2;
  - Kn_GLL 4.3, |θ_c| 4.4, Cf 5.7, λ_w/L 5.8, |u_slip| 7.1, Ch_cfd 7.6;
  - Re 8.6, T_jump 9.2, κL 9.3, T_gas 10.6, Mach 10.9, ∂p/∂s 11.6, r_c/L 11.9;
  - ∂u_t/∂n 13.9, ∂T/∂n 15.5, ∂ρ/∂n 16.2, ∂T/∂s 17.2.
- **Candidates to drop** (the bottom of both rankings): ∂u_t/∂n, ∂T/∂s, ∂T/∂n, ∂ρ/∂n. The input subset has not been
  chosen yet (user decision).

## 2. Cp, Cf and Ch on held-out stations

Errors are % of each case's peak |DSMC|, over the predicted stations, given as median / 90th percentile.

| | NS | oracle | GP | GP 95 % band covers DSMC |
|---|---|---|---|---|
| **all families:** Cp | 7.7 / 59 | 0.07 / 0.7 | **0.47 / 3.2** | 93.0 % |
| Cf | 81 / 353 | 0.00 / 0.00 | **1.29 / 6.2** | 96.3 % |
| Ch | 41 / 376 | 0.00 / 0.07 | **0.74 / 10.2** | 98.8 % |
| **smooth only:** Cp | 5.9 / 32 | 0.11 / 0.4 | **0.47 / 3.2** | 97.4 % |
| Cf | 64 / 183 | 0.00 / 0.00 | **1.24 / 6.6** | 97.8 % |
| Ch | 35 / 110 | 0.01 / 0.08 | **1.01 / 11.9** | 99.2 % |

**R² over all stations:**

| | NS | GP |
|---|---|---|
| all families: Cp / Cf / Ch | −6.3 / −91 / −81 | 0.976 / 0.982 / 0.955 |
| smooth only: Cp / Cf / Ch | 0.70 / −5.4 / −1.7 | 0.991 / 0.983 / 0.992 |

**GP median error by family, all-family model** (Cp / Cf / Ch, % of peak):

| family | held-out cases | Cp | Cf | Ch |
|---|---|---|---|---|
| biconvex | 8 | 0.40 | 0.95 | 0.60 |
| c_blob | 3 | 1.33 | 2.34 | 1.84 |
| diamond | 7 | 0.44 | 1.07 | 0.69 |
| diamond_sharp | 6 | 0.38 | 1.59 | 0.44 |
| **diamond + diamond_sharp, pooled** | **13** (483 stations) | **0.43** | **1.24** | **0.55** |
| ellipse | 10 | 0.44 | 1.38 | 0.96 |
| fourier_blob | 5 | 0.45 | 1.42 | 0.88 |
| naca4 | 6 | 0.34 | 0.79 | 0.39 |
| superellipse | 6 | 0.89 | 2.32 | 1.96 |

The pooled row is the paper's single "diamond" family (sharp diamonds counted as diamonds, as in the shape key and
the parity plot). It is the median over the 483 pooled stations, not an average of the two family medians. Same
metric and stations as `gp_fluxes.py`: predicted stations only (density ratio < 10), corner stations included.
Recomputed 2026-11-22 from `gp/final_all/fluxes/fluxes.npz`, reproducing the two family rows exactly.

**Smooth-only model, by family:**

| family | Cp | Cf | Ch |
|---|---|---|---|
| c_blob | 0.95 | 1.79 | 1.25 |
| ellipse | 0.32 | 0.85 | 0.68 |
| fourier_blob | 0.50 | 1.11 | 1.09 |
| superellipse | 0.62 | 1.80 | 1.63 |

**Sharp vertices: the one real failure, of the closure rather than the GP.**
- The oracle misses Cp by up to 53 % of peak at vertex stations.
- 15 of 1,712 stations exceed 5 %, 13 of them flagged `corner` on sharp diamonds (c111, c148, c150, c180, c236, c237).
  The other 2 are on regular diamonds: c184 station 32 and c223 stations 30–31.
- A vertex station spans two faces with different normals, so the diffuse-wall closure doesn't apply.
- Example: at the c150 diamond_sharp leading edge, DSMC has Cp 1.86 and Ch 0.71, the oracle gives 2.40, and the GP
  gives 0.43 and 0.12.
- The corner convention is still provisional. For the paper, flag or exclude corner stations.

## 3. All families vs smooth only, on the same 646 smooth held-out stations

| | all-family model | smooth-only model |
|---|---|---|
| Cp median / 90th pct | 0.60 / 3.9 % | 0.47 / 3.2 % |
| Cf median / 90th pct | 1.71 / 7.5 % | 1.24 / 6.6 % |
| Ch median / 90th pct | 1.19 / 14.5 % | 1.01 / 11.9 % |
| 95 % coverage (Cp / Cf / Ch) | 97 / 98 / 100 % | 97 / 98 / 99 % |

**Coefficient R² on the matched stations (all / smooth):**

| target | all | smooth | | target | all | smooth |
|---|---|---|---|---|---|---|
| log density ratio | 0.927 | 0.964 | | a₂₁₀ | 0.915 | 0.926 |
| θ_r | 0.956 | 0.972 | | a₀₁₀ | 0.966 | 0.978 |
| a₀₀₀ | 0.871 | 0.906 | | a₀₂₀ | 0.952 | 0.967 |
| a₁₀₀ | 0.894 | 0.936 | | a₀₃₀ | 0.975 | 0.961 |
| a₁₁₀ | 0.917 | 0.961 | | a₀₀₂ | 0.948 | 0.970 |
| a₂₀₀ | 0.908 | 0.940 | | a₀₁₂ | 0.925 | 0.947 |

Training on the sharp families costs accuracy on smooth bodies for 11 of 12 targets and for every flux. This is the
same finding as the pilot (`docs/future/per_geometry_surrogates.md`).

## 4. Figures (`docs/figures/`, svg + png; index in `docs/figures/README.md`)

| figure | content |
|---|---|
| `gp_parity_final_all`, `gp_parity_final_smooth4` | GP vs DSMC for the 12 targets, coloured by family in the design-pairplot colours; sharp diamonds shown as "diamond" (`--keep-sharp` separates them); coefficient panels labelled ĉ_{klm} in (t, n, s) order |
| `gp_surface_fluxes_final_all`, `gp_surface_fluxes_final_smooth4` | Cp, Cf, Ch around the body, one median-Kn held-out case per family |
| `..._nogrid` | the same without grid lines |
| `..._best_nogrid` | the best-predicted held-out case per family (`--pick best`) |
| `gp_surface_fluxes_smooth4_12[_nogrid]` | the first 12-GP pilot, same style |
| `case_fields_stations` | how the data are gathered: NS and DSMC pressure around c039_fourier_blob_16 (Kn 1.97, M 7.7), with the 30 stations; the inset shows the δ ≈ 0.01 L strips at the stagnation point |

**Surface plots:**
- **x-axis:** wall distance from the leading edge, s/S ∈ [−½, ½], positive over the upper surface. It is continuous on
  any wall, whereas the centroid angle folds back on a concave c_blob.
- **Lines:** DSMC solid black, NS faded dashed black, GP solid blue with its 95 % band.
- **Cf** is the shear in the local flow direction.
- **y-range:** follows DSMC and the GP band. A single-station NS spike at a sharp leading edge (Cp up to about 10) is
  clipped and marked "NS off scale".

**Best case per family, all-family model** (mean over Cp/Cf/Ch of the median station error; family median in
brackets):

| family | case | error |
|---|---|---|
| naca4 | c189 | 0.22 % (0.52 %) |
| biconvex | c004 | 0.32 % (0.76 %) |
| diamond | c184 | 0.35 % (0.64 %) |
| ellipse | c088 | 0.41 % (1.08 %) |
| diamond_sharp | c148 | 0.50 % (0.75 %) |
| fourier_blob | c218 | 0.65 % (0.90 %) |
| superellipse | c010 | 1.03 % (1.85 %) |
| c_blob | c090 | 1.20 % (1.38 %) |

**Best case per family, smooth model:** c088 ellipse 0.32 %, c242 fourier_blob 0.36 %, c010 superellipse 0.83 %, c020
c_blob 0.92 %.

## 5. Reproduce
```
source env_gp.sh
sbatch -p cfarhat -N 1 -c 24 --mem=96G -t 08:00:00 --wrap "python3 scripts/gp_train.py --tag final_all"
sbatch -p cfarhat -N 1 -c 12 --mem=48G -t 03:00:00 --wrap \
    "python3 scripts/gp_train.py --families ellipse,fourier_blob,superellipse,c_blob --tag final_smooth4"
python3 scripts/gp_fluxes.py --tag <tag>                          # after training; under 1 min
source env.sh
python3 scripts/figures/fig_gp_parity.py --tag <tag>
python3 scripts/figures/fig_gp_surface_fluxes.py --tag <tag> [--no-grid] [--pick best] [--per-case]
```

## 6. Caveats and next steps
- **Only one case-hash split, with few held-out cases in some families** (c_blob 3, fourier_blob 5). Case-grouped
  5-fold CV would put error bars on every number.
- **The recipe was partly tuned on earlier held-out scores:** the noise floor and the input list. For final numbers,
  freeze the recipe and score once on cases kept aside.
- **Error normalisation:** % of peak overstates errors on hot walls where total Ch is near zero (c108, c080).
- **Corner stations:** the diffuse closure fails at sharp vertices, as described in §2.
- **Lee-side stations with density ratio ≥ 10 are not predicted.** DSMC and NS are still drawn there in the figures.
- **Open:** the input subset (ARD ranking above), and possibly a fixed per-station DSMC noise
  (`targets_noise.json`) plus a learned nugget instead of the noise floor.
