# Future direction: per-geometry surrogates over a flight envelope

**Status:** an idea for after the current workflow and publication. **This is not a decision and does not change
the plan:** the general, multi-geometry model of DECISIONS M5, M7 and M8 stays the current goal.
Recorded 2026-11-12, from the first GPyTorch results on campaign v2.

## The idea
Train for high accuracy on **one geometry** instead of one model for all shapes:
- pick a specific body;
- run DSMC and CFD over an envelope of flow conditions (Mach, altitude or Kn, and wall temperature);
- fit a GP for that body alone, and use it only for that body.

## Why the first results point this way
From `scripts/gp_train.py` on 2026-11-12: 18 shared inputs, factored targets, one held-out split by case-name
hash.

- **A narrower dataset predicts better.** Training on the 4 smooth families instead of all 8 improved held-out R²
  on *the same* smooth-body stations for every target:

  | target | all 8 families | smooth families only |
  |---|---|---|
  | log density ratio | 0.944 | 0.967 |
  | a₀₀₀ | 0.822 | 0.878 |
  | a₁₀₀ | 0.885 | 0.930 |
  | a₁₁₀ | 0.792 | 0.922 |
  | a₂₀₀ | 0.825 | 0.907 |

  In the all-family model, a₁₁₀ on c_blob fell to R² 0.11 and a₂₀₀ on superellipse to 0.17.
- **One stationary kernel and one noise level do not fit every geometry.**
  - The sharp families (vertices, large coefficient values) set the hyperparameters.
  - The all-family model is overconfident overall (88–93 % coverage) but too cautious on smooth stations
    (96–99 %).
- **Stations are strongly correlated within a case** (M5). The effective sample size is the number of distinct runs,
  not stations. A general model spends those runs spread across geometry space.

## What a per-geometry model would look like
- **Geometry inputs become constant** (κL, θ_c and r_c/L are fixed per station). The input space reduces to:
  - the flight condition: Mach, Kn or altitude, T_w, about 3 to 4 dimensions;
  - plus the position along the wall.
- **Structure an exact GP could exploit.** Each run gives every station at one condition. A kernel that is the
  product of a condition part and a station part (Kronecker / separable), or a multi-output GP indexed by
  station, keeps an exact GP cheap even with many runs.
- **Active learning (M7) is easier in 3 to 4 dimensions.** Placing the next DSMC run where the GP variance is
  largest becomes practical, and the envelope can be covered densely.

## Relation to the current plan
- **M8 already contains part of this:** a foundation model trained on pooled geometries, then an exact residual GP
  per geometry, fitted on a few runs of the target body. Its stated scope compares zero-shot, few-shot and
  from-scratch on a held-out geometry.
- **The from-scratch per-geometry arm of that comparison is this idea.** The question is whether it wins outright
  at a realistic DSMC budget, which would make the general model a starting point rather than the product.

## Costs and risks
- **Every new geometry needs its own DSMC campaign.** That is where the cost goes, so it pays off only for bodies
  that matter enough (a specific vehicle or a test article).
- **No transfer to new shapes, and no extrapolation outside the envelope.** The GP variance at least flags the
  latter.
- **Single-geometry data has its own limits.** Lee-side, near-vacuum stations (L6) and curvature-limited stations
  stay as hard on one body as on many.

## Questions to answer when this is picked up
1. How many runs does one geometry need for a given Cp/Cf/Ch accuracy? Use a learning curve over runs on one
   well-sampled body.
2. How should the station dimension enter: as a continuous input (arc length or θ_c), or as an output index
   (multi-output GP)?
3. Which design and envelope: LHS seed plus variance-driven active learning (M7) over Mach × Kn × T_w?
4. Per-geometry from scratch against foundation + residual (M8) at the same DSMC budget.

## Caveats on the evidence
- One case-hash split.
- Few held-out cases per family: c_blob 3, superellipse 4, fourier_blob 1.
- Repeat the family comparison with case-grouped k-fold CV before relying on it.
