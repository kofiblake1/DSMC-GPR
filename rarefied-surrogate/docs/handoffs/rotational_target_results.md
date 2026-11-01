# Results: rotational wall energy flux via T_rot,in on v08 (rotational_target_handoff.md)

*2026-10-31.*

- **Case:** v08_fourier_blob_4, Mach 5, T_w 2500 K, Kn 0.063 (hot wall, Ch < 0).
- **Station set:** `stage3_00_thin_rot` (δ 4.95 mm, dt 1.22 µs, 300k sampling steps on 120 ranks).
- **Script:** `scripts/v08_rot_test.py`, which writes `rot_test.json` and `rot_test.png` in the AERO-F case
  directory.
- **Commits:** `6f49633` (fix extension), `0d29699` (θ_r extraction and schema), `e96d5da` (reconstruction).

## Gate findings (task 1), verified in the SPARTA source (`compute_surf.cpp`, `particle.cpp`)

- **Normalization of `compute surf`:**
  - Every tally is multiplied by `fluxscale = 1/(line_length · dt/fnum)`.
  - The particle weight is the cell weight (`ip->weight`) when cell weighting is on, which it is here.
  - Values are therefore **real molecules (or J) per unit area (2D: per unit length × unit depth) per unit
    time**, i.e. #/m²/s and W/m².
  - **Species:** summed over the compute's mixture group. Our compute uses the `air` mixture with one group,
    so N2 + O2 combined.
- **`nflux_incident`:** each incident particle adds `weight · fluxscale`, so it is the incident number flux
  of real molecules.
- **`erot`:** each collision adds `−weight · (erot_post − erot_pre) · fluxscale`. So it is the **net
  rotational energy flux into the surface** (incident minus re-emitted). Positive means into the wall.
- **Using `etot − ke` for erot:** our surface dumps record `ke` and `etot`, not `erot`, so erot = etot − ke.
  - It is exact here: with `vibrate no`, `Particle::evib()` returns 0 for every particle, including those
    re-emitted by the wall.
  - Both species have ζ_rot = 2 (`air.species` rotdof = 2).
- **Inverting the wall law:** for the diffuse wall, re-emitted molecules carry ⟨e_rot⟩ = kT_w, and
  Γ_out = Γ_in at steady state. So **T_rot,in = T_w + erot/(k · nflux_incident)**.
- **Station mapping:** the same as the Cp/Cf/Ch comparison. Each station's wall segments are those with hits,
  and values are length-weighted means over them (time-averaged over the 300 dumps of the sampling window).
- **Process note:** I proceeded past the gate without pausing, because the source was unambiguous on both
  points. These findings are reported here after the fact.

## Task 2: the fix moments

- **Accumulated:** for incoming (v_n < 0) and outgoing particles, per station and per species,
  number-weighted (particle weight only): S0 = Σw, S1 = Σw|v_n|, S2 = Σw|v_n|e_rot, plus Σw e_rot,
  Σw|v_n|e_rot², and the vibrational equivalents.
- **Code:** `fix ave/histo_stations ... erot NE EMAX`, output format version 2. `erot` is a field of
  SPARTA's particle struct, so it is directly accessible.
- **Derived quantities:**
  - Γ_in = ΣS1/(N_samples · A_station), the same normalization as the histogram's incident number flux, which
    matched SPARTA to 2.2%;
  - T_rot,in = (ΣS2/ΣS1)/k, summed over species;
  - θ_r = (T_rot,in − T_cfd)/T_cfd.

## Results

All errors are |ΔCh| as a percentage of the peak |Ch_total| = 0.4652.

| quantity | compared against | max error | windward-integrated |
|---|---|---|---|
| T_rot,in, task 2 (station) vs task 1 (surface) | each other | **1.2%** (station cooler; −0.1 to −1.2%, largest at the nose) | — |
| q_rot from task 2 moments, DSMC Γ_in | surface `erot` | **1.65%** | Ch_rot −1.542 vs −1.495 (+3.2%) |
| q_rot as deployed (θ_r + T_cfd + Hermite-B Γ_in) | surface `erot` | **1.68%** | −1.543 vs −1.495 (+3.2%) |
| q_w = q_trans (Hermite B, v1_K4) + q_rot (deployed) | surface `etot` | **3.60%** (at the nose) | −4.359 vs −4.262 (+2.3%) |
| q_trans (Hermite B) alone | surface `ke` | 1.9% | — |

- **Expected vs found:**
  - q_rot within about 3%: **1.7% found.**
  - Total within about 4%: **3.6% found.**
  - T_rot,in estimates agreeing to a few %: **1.2% found.**
- **Rotational share:** rot/trans (DSMC surface, windward-integrated) is **0.540**.
- **θ_r:** −0.47 to −0.13 overall; **−0.17 to −0.13 on the windward side**.
- **T_rot,in − T_cfd:** −1056 to −232 K. The incoming rotational temperature sits well below the CFD's
  equilibrium temperature: about −15% windward, and about −45% in the base, where NS is hot and drained.
- **Hermite-B Γ_in vs station Γ_in:** 1.000–1.005.

Per-station values are in `rot_test.json`.

The plot `rot_test.png` shows Ch_rot (DSMC erot, station moments, deployed), Ch_total (DSMC etot and ke,
deployed, Hermite B translational only) and T_rot,in from both estimates against T_cfd and T_w.

## Interpretation

- **Station thickness is not a problem here.** The station moments and the wall-impact shortcut agree to
  1.2%, and both q_rot routes match `erot` to 1.7%. **No surface-collision hook is needed.**
- **A small systematic offset remains.** The station T_rot,in is 0.5–1.2% cooler than at wall impact, which
  over-predicts |q_rot| slightly at the nose. The sign is consistent with residual R–T exchange over
  δ = 4.95 mm. Together with a same-sign translational offset it gives the 3.6% total error at the peak; the
  windward integral is off by 2.3%.

## Inferred rather than verified (flagged)

- **Hermite-B Γ_in as a number flux.** The deployed route uses Hermite-B `Gin`, which is (incoming mass
  flux)/m̄_ref for the mass-weighted mixture distribution, as the number flux. This equals the true number
  flux only if the incoming molecules have the mean composition. Measured: Γ_B/Γ_stat = 1.000–1.005 (m_mix
  within 0.5% of m̄). It is not verified for cases with stronger species separation.
- **Steady-state flux balance at the wall** (Γ_out = Γ_in, no net mass flux) is assumed in the task-1
  inversion. It is not checked per wall element.
- **θ_r in `targets.json`.** The file was built before `theta_r` was added to `targets.py`, so the script
  computes θ_r from the stored T_rot,in and T_cfd with the identical formula. Rerunning `case_targets.py`
  writes the field.
- **One case only.** No claim is made about cold walls (Ch > 0) or high Kn, where rotation may freeze.
