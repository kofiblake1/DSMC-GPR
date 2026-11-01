# Handoff: rotational wall energy flux via T_rot,in (test on v08)

**Scope:** rotation only. Vibration, CLL walls, base-solver changes and extra diagnostics are out of scope.

**Repo conventions:**
- Commit before editing and consolidate → commit → verify → refactor.
- Keep large data out of git (`data/registry.yaml`).
- Ask before modifying SPARTA source beyond our custom fix `fix ave/histo_stations`.

## Goal

The corrector's heat-flux target becomes the **total** wall energy flux (translational + rotational), matching SPARTA `etot`. The velocity histograms cannot see rotational energy, so we add one learned scalar per station.

## Definitions (fully diffuse wall, accommodation 1)

```
q_w     = q_trans + q_rot
q_trans = E_in,trans − 2 k T_w Γ_in                 (existing Hermite (B) incoming-half closure)
q_rot   = Γ_in · k · (T_rot,in − T_w)

T_rot,in = ⟨e_rot⟩_in / k                            (definition; ζ_rot = 2 for N2 and O2)
⟨e_rot⟩_in = Σ w|v_n| e_rot / Σ w|v_n|   over incoming particles (v_n < 0)

θ_r = (T_rot,in − T_cfd) / T_cfd                     ← the new learned target
```

- `⟨·⟩_in` is **flux-weighted** (weighted by |v_n|), not density-weighted. Do not use station or cell T_rot, which mixes in wall-emitted molecules.
- Accumulate **number-weighted** (particle weights only, no mass weighting) and **per species**, then combine. This is unlike the mass-weighted velocity histogram.
- Do **not** learn q_rot or Ch directly. At deployment, q_rot is computed from the predicted θ_r through the formula above, using the model's Γ_in.

## Tasks

### 1. Shortcut T_rot,in from existing v08 output (no new DSMC run)

Invert the wall law with SPARTA surface data per wall element:

```
T_rot,in = T_w + erot / (k · nflux_incident)
```

**Gate — verify against the SPARTA docs/source and report before continuing:**
- the sign convention of `compute surf ... erot` (net flux *into* the surface);
- the units of `erot` and `nflux_incident` (per area per time? per real or simulated particle? per species?).

Map wall elements to the 30 stations the same way the existing Cp/Cf/Ch comparison does.

### 2. Flux-weighted rotational moments in the custom fix

In `fix ave/histo_stations`, for incoming particles (v_n < 0), per station and per species, accumulate:
- `S0 = Σ w`
- `S1 = Σ w|v_n|`
- `S2 = Σ w|v_n| e_rot`

Use the same sampling as the existing histograms. Also write the outgoing-half equivalents, as a diagnostic only.

This needs `erot` from the particle struct, so confirm it is accessible inside the fix. Rerun v08 stage 3.

Compute:
- `Γ_in` = S1 / (samples · station area · dt-normalization) — use the same normalization as the existing incident number flux, which matched SPARTA to 2.2%;
- `T_rot,in = (S2/S1)/k`, summed over species;
- `θ_r`.

### 3. Add θ_r to the target pipeline

- Extract θ_r per station into the same dataset/schema as the Hermite targets, alongside the log density ratio and the shape coefficients.
- Add the reconstruction function `q_rot(θ_r, T_cfd, Γ_in, T_w)` and the total `q_w` to the flux-recovery module.
- **No GP training on v08 alone.** Wire θ_r in so it trains with everything else once more cases are rerun.

## Test: recover the full energy flux on v08

v08 conditions: Mach 5, T_w = 2500 K, Kn 0.063, hot wall, Ch < 0 everywhere.

Normalize as Ch = q / (½ρ∞U∞³). Report errors as an **absolute** difference in Ch, expressed as a % of the peak |Ch_total|.

Per station, tabulate:

| quantity | compare against |
|---|---|
| T_rot,in from task 1 vs task 2 | each other (consistency of the two estimates) |
| q_rot from task 2 moments, using DSMC Γ_in | SPARTA surface `erot` |
| q_rot from θ_r + T_cfd + **Hermite-(B) Γ_in** (as deployed) | SPARTA surface `erot` |
| q_w = q_trans (Hermite B, K ≥ 4) + q_rot (previous row) | SPARTA surface `etot` |

Also report:
- windward-integrated values;
- the rot/trans ratio;
- the range of θ_r and T_rot,in − T_cfd.

**Expected outcomes, to report against:**
- q_rot vs `erot` within about 3% of peak;
- total q_w vs `etot` within about 4% of peak (translational alone gave 2.9% vs `ke`);
- the two T_rot,in estimates agree to a few %.

If station-based q_rot misses `erot` while task 1 matches, suspect station-thickness contamination. In that case, report it and propose sampling at the wall-impact event (a surface-collision hook). Ask before modifying SPARTA source.

## Deliverables

- Code changes as separate commits (fix extension; extraction/schema; reconstruction).
- A script that runs the v08 test end to end.
- A short results note containing:
  - the gate findings;
  - the table above;
  - integrated errors;
  - a plot of Ch_rot and Ch_total vs Φ (DSMC vs reconstructed);
  - anything inferred rather than verified, flagged explicitly.
