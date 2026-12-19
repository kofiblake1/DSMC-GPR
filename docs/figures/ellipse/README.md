# Shock-driven ellipse (DSMC-FEM vs Chen et al. 2012): figure index

Procedure, run map, solver changes and archive: `~/DSMC-GPR/docs/handoffs/ellipse_validation.md` (start there).

Style: the rarefied-surrogate style guide (`~/DSMC-GPR/rarefied-surrogate/docs/figures/README.md`). Scripts are in
`~/DSMC-GPR/scripts/ellipse_figures/`. Run them with `source ~/DSMC-GPR/rarefied-surrogate/env.sh`; for the digitizer,
also run `ml system poppler/0.47.0` after it.

## Data (`data/`)

| file | from | content |
|---|---|---|
| `chen2012_{force,traj,torque}_kn{0.001,0.1,1}.csv` | `digitize_chen2012.py` | Chen et al. JCP 231 (2012) Figs. 13 (F_x vs t), 12 (centre trace) and 14 (torque), read from the PDF's vector paths (`docs/papers/shock_driven_ellipse.pdf`). The tick fit is exact to about 3e-5 of the axis range. As a check, integrating the Kn = 0.1 F_x with m = 1.57e-4 kg/m gives the trace's end point x = 1.388 m. |
| `dsmcfem_kn<tag>{,_rigid,_loads}.csv` | `ellipse_data.py` | Tags `1`, `0.1`: summer 2026 SPARTA + AERO-S runs (Kn = 1 job 42724796; Kn = 0.1 job 42725991, 0.2 m box, stopped at 3.25 ms): F_x, F_y, and a rigid-fit centre trajectory and rotation (`_rigid`: the raw fit every 1e-4 s) |

## Figures

| figure | script | content |
|---|---|---|
| `ellipse_vs_chen_combined` | `fig_ellipse_vs_chen.py` | Both Kn on the same axes: F_x vs t (log scale), and y_c vs x_c zoomed to the DSMC-FEM extent |
| `ellipse_vs_chen_panels` | same | One column per Kn over the paper's full range: F_x vs t (top), y_c vs x_c (bottom) |
| `ellipse_rotation` | `fig_ellipse_rotation.py` | Torque (DSMC-FEM as I·θ̈; dotted: plus the linear-AERO-S arm error kθ) and rotation, per Kn, against Chen (rotation from their torque integrated twice) |
| `ellipse_removal_fix` | `fig_ellipse_removal_fix.py` | Kn = 1: old against fixed cut-cell particle removal at coupling steps 1e-5 / 5e-6 / 1e-6 s, against Chen: F_x, F_y, rotation, trajectory |
| `ellipse_kn01_removal_fix` | `fig_ellipse_kn01_removal_fix.py` | Kn = 0.1: old against fixed cut-cell particle removal at coupling steps 1e-5 / 5e-6 / 1e-6 s, against Chen: F_x, F_y, rotation, trajectory |
| `ellipse_torque_compare` | `fig_ellipse_torque_compare.py` | Kn = 0.1: torque compared directly with Chen Fig. 14 at three coupling steps: M_z(t), M_z(θ), angular impulse per half-cycle, double-integration self-check |
| `ellipse_convergence` | `fig_ellipse_convergence.py` | Kn = 0.1: θ extremes and mean F_x against coupling step (1e-5 / 5e-6 / 1e-6 s), first-order extrapolation to zero, Chen |
| `ellipse_publication_kn1`, `ellipse_publication_kn01` | `fig_ellipse_publication.py` | Publication comparison with Chen, one per Kn, single column: (a) F_x(t), (b) M_z(t), (c) y_c(x_c) in the same unit on both axes (Kn = 1 mm, Kn = 0.1 m); DSMC-FEM at coupling step 1e-6 s (0.1 ms running mean on loads), clipped to the end of Chen's data | paper |
| `ellipse_coupling_step` | `fig_ellipse_coupling_step.py` | Kn = 0.1, coupling step 1e-5 s against 5e-6 s, 0–7 ms, against Chen: F_x, torque, rotation, trajectory |
| `movies/ellipse_trajectory.mp4`, `movies/ellipse_trajectory_{t3p2ms,final}` | `movie_ellipse_trajectory.py` (dev partition, ~2 min) | Lab-frame motion of both ellipses (DSMC-FEM filled, Chen reconstructed dashed), Kn = 1 and 0.1 (nonlinear runs), 0 to the end of the Kn = 0.1 data |

Shared code: `ellipse_kin.py` (kinematics of both codes; the reconstruction of Chen's x(t), θ(t)) and
`free_molecular.py` (collisionless force and torque on the ellipse, and the arm-error stiffness k = −Σ r₀·f).

**Finding (2026-12-14):** the summer AERO-S decks (`ShockEllipse`) have `*NONLINEAR` commented out. The linear model
keeps the moment arms at the reference attitude, while SPARTA loads the rotated body. That adds a restoring torque
−kθ with k = −Σ r₀·f: 2.08e-3 N·m/rad from free-molecular loads at Kn = 1, against 2.1e-3 fitted from the run. So
the DSMC-FEM ellipse rocks about its initial attitude instead of swinging through broadside as in Chen. Drag is
unaffected; lift and the trajectory are wrong.

**Nonlinear rerun, Kn = 1 (2026-12-14):** `$SCRATCH/DSMC_FEM_VALIDATION_P1/ELLIPSE/KN_1.0_NL` (job 55858983, 1 node,
16 min). It is identical to the summer KN_1.0 run except that `NONLINEAR` is on and AERO-S writes every step plus
`dsmcforx/y` (data: `dsmcfem_kn1_nl*.csv`, `_loads` = the applied loads and the torque about the current centre).
- Torque now stays positive and follows Chen: 0.22 against 0.25 mN·m early, and equal (0.206) at 3.5 ms.
- θ at 3.57 ms is 16.3° against Chen's 18.0°; the linear run reached 10.4°.
- Torque from the applied loads matches I·θ̈ to within 2%.
- F_x is within −1.2% on average (worst 2.9%).
- The trajectory slope y/x is unchanged (−0.176 against −0.21): at Kn = 1 the rotation is too small for the arm
  error to matter. The ~17% lower lift ratio is a genuine aerodynamic difference.
The figures now show this run for Kn = 1, with the summer linear run faded.

**Nonlinear body-frame run, Kn = 0.1 (2026-12-15):** `$SCRATCH/DSMC_FEM_VALIDATION_P1/ELLIPSE/KN_0.1_NL_BF`
(job 55894927, 20 nodes, 12.3 h, completed to 13 ms; data `dsmcfem_kn0.1_bf*.csv`). It matches the inertial check run
`KN_0.1_NL_TC_3ms` over 0–3.2 ms (F_x +0.8%, F_y −1.7%, θ within 1.2°, centre within 0.5 mm). All figures and the
movie show it for Kn = 0.1, with the summer linear run faded; the movie's Kn = 0.1 panel follows the bodies.
- x(t) tracks Chen (1.335 m against 1.387 m at 13 ms); torque agrees to ~6.5 ms, then lags.
- The pitch oscillation about broadside grows in ours (+50°, −56°, +64° about θ = 45°; peaks 95° at 3.2 ms and
  109° at 10.6 ms) and stays level or decays in Chen's (+41°, −45°, +37°; peaks 86° and 82° at 9.7 ms).
- F_x swings follow the attitude: mean −5.2% over 13 ms, minimum 1.6 against 2.1 N/m. y_c ends at +2.0 mm against
  Chen's −4.8 mm.
- Every input Chen gives (§4.1) matches the deck. Load-averaging plus explicit-coupling lag (~15 µs) accounts for
  only ~5% amplitude growth per period, not the ~28% seen.

**Coupling-step test, Kn = 0.1 (2026-12-16):** `KN_0.1_NL_BF_HALFDT` (job 56025769, 0–7 ms, 6.6 h on 20 nodes; data
`dsmcfem_kn0.1_half*.csv`) is identical to `KN_0.1_NL_BF` except that the coupling step is 5e-6 s instead of 1e-5 s.
The result is NOT converged in the coupling step, and halving it moves everything toward Chen:
- first rotation peak 95.2° → 91.9° (Chen 86.2°); return swing −11.4° → −3.9° (Chen ~0°);
- mean F_x over 0.2–7 ms 2.526 → 2.598 N/m (Chen 2.592);
- y_c at 6.6 ms +3.7 → +1.9 mm (Chen −1.5 mm).
If the error is first order in the coupling step, the extrapolated values (peak ~88.6°, return ~+3.6°) sit close to
Chen's. The load-lag estimate (~1.5e-5 s) predicts much less sensitivity than this, so the mechanism is not yet
identified.

**Cut-cell particle removal fixed, Stage 1 (2026-12-16):** `fix AERO_S` used to delete every particle in every cut
cell on each surface move (copied from `MoveSurf::remove_particles`). It now deletes only particles enclosed by the
moved surface (`remove inside`, the new default; `remove all` keeps the old behaviour), using SPARTA's
`point_outside_surfs` / `outside_surfs` test. Kn = 1 body-frame runs `KN_1.0_RI_C{100,50,10}` (data `dsmcfem_kn1_ri*`):
- The loads no longer depend on the coupling step: F_x over 2–4 ms is 0.3435 / 0.3437 / 0.3438 at 1e-5 / 5e-6 /
  1e-6 s (old code: 0.3373 / 0.3331 / 0.2850).
- Against Chen: mean F_x +0.1% (old −1.3%); trajectory slope y/x −0.213 against −0.207 (old −0.176); θ(3.57 ms)
  18.9° against 18.0° (old 16.3°). The old ~17% lift gap was this artifact.
- `fix grid/check ... outside yes` at 1e-6 s reports no particles inside the body. The `remove all` rerun
  reproduces the original run bit for bit.
- About 17,000 particles are deleted over the whole run whatever the coupling step: these are the swept ones that
  Stage 2 will handle. Removal cost: +1% at 1e-5 s; +13% loop time at 1e-6 s, mostly the 10× grid re-cut.

**Stage 2, swept particles get their wall collision (2026-12-16):** `remove collide`, now the default. A particle
the moved surface encloses is put just outside the surface it crossed and collided with it (diffuse at the wall
temperature and velocity), and the collision is tallied into the surface computes. The surface move now runs at
`start_of_step`. Kn = 1 runs `KN_1.0_RC_*`, `KN_1.0_TC_R{C,I}_C100`, `KN_1.0_BF0_RC_C100` (data
`dsmcfem_kn1_{rc*,tcrc,tcri,bf0rc}`):
- F_x over 2–4 ms is 0.3436 / 0.3440 / 0.3442 at 1e-5 / 5e-6 / 1e-6 s. Stage 2 agrees with Stage 1 to 0.1% at
  Kn = 1, where the body is slow; about 17,000 particles per run get the collision.
- The inertial frame now matches the body frame (F_x 0.3437 against 0.3436, F_y −0.0606 for both). The body frame
  with the body on a grid vertex (no box offset) now matches too (F_y −0.0606). The earlier 4% "grid-alignment" lift
  bias was the deletion artifact, so the box offset is no longer needed.
- Against Chen: F_x +0.1%, slope −0.213 against −0.207, θ(3.57 ms) 18.9° against 18.0°.
- Cost: +1% loop time at 1e-5 s.
- `fix grid/check` at 1e-6 s found 2 particles inside the body (steps 16950 and 22510). A post-placement outside
  test was then added to `swept_collide()`, deleting a particle if it still tests as inside;
  `KN_1.0_RC_C10_CHECK2` reruns the check.
- The CHECK2 rerun still shows about 1 particle inside the body at a time. The cause is not the new code: SPARTA
  only collides particles that reach a surface from the gas side, and skips the surface just hit for the rest of
  the step. A molecule re-emitted (diffuse plus wall velocity) more slowly than a receding wall therefore passes
  into the body. This is present in every version of the coupling. Those particles are put back and collided at
  the next surface move. Estimated effect at Kn = 0.1 is ≤ 0.03% of wall collisions, so it is left as is.

**Final Kn = 0.1 set (submitted 2026-12-16):** `KN_0.1_RC_C500`, `_C250`, `_C50` (Stage 2 code, body frame, box
offset, 0–13 ms, coupling 1e-5 / 5e-6 / 1e-6 s), run one after another on 20 nodes (jobs 56089564 → 56089565 →
56089566). Data tags `0.1_rc500/250/50`.

### Kn = 0.1 on the Stage 2 code (2026-12-17)

`ellipse_kn01_removal_fix` (`scripts/ellipse_figures/fig_ellipse_kn01_removal_fix.py`): `KN_0.1_RC_C500` (1e-5 s, 0–13 ms) against the old-removal production run `KN_0.1_NL_BF` (faded) and Chen. The 5e-6 s and 1e-6 s runs are drawn automatically once `ellipse_data.py` has extracted them.

The fix leaves drag unchanged (within 1–3%) and raises |F_y| by about 4%. Every θ extreme grows by 0.4–1.4°: peaks 95.6° and 110.8°, trough −12.3°. Chen has 86.3°, 0.2° and 81.8°. So the deletion was a small damping, not the cause of the gap to Chen.

Correction: the old halved-coupling run (peak 91.9°, trough −3.9°) is not just a deletion artifact. At the same 1e-5 s step, the deletion moved peak 1 by only 0.4° and the trough by 0.9°. Doubling its frequency explains about 1–2° of the 3.7° / 8.4° shift against `0.1_rc500`. The rest is the coupling step, which the RC chain measures. `ellipse_vs_chen_*` and `ellipse_rotation` now show `1_rc100` / `0.1_rc500`.

Remaining Stage 2 deletions: up to about 3,700 per coupling event at 1e-5 s, about 13% of swept particles at peak rotation rate. These are cells swept fully inside within one coupling step.

### Torque compared directly with Chen, Kn = 0.1 (2026-12-18)

`ellipse_torque_compare`, comparing `KN_0.1_RC_C50` (1e-6 s, data to 10.6 ms) with Chen's torque.

- **Self-check.** Double-integrating our own torque reproduces our rigid-fit θ within 1.1° over 10.6 ms, so the double integration used for Chen's θ is not the source of the gap.
- **Equilibrium angle.** Our torque crosses zero at θ = 44.7–45.3° on every swing, i.e. broadside, as symmetry requires. Chen's crosses at 43.6°, 40.3° and 40.8°. Their torque at θ = 45° is −0.15 to −0.44 mN m/m whichever way the body swings, so it is an offset, not damping. The rate-dependent (damping) part is small in both, about 0.04–0.05 mN m/m.
- **Explaining Chen's decaying amplitude.** Their equilibrium drifts down from about 43° to 40.5°, and each peak is about twice the equilibrium (81.8° ≈ 2 × 40.9°).
- **Stiffness.** Ours is about 6% higher: M(10°) − M(80°) is 6.62 against 6.26 mN m/m on swing 1, and 5.72 against 5.37 on swing 3. That is consistent with our about 1.5% phase lead.
- **Angular impulse per half-cycle,** ours / Chen: 1.017, 1.065, 1.092.
- **Cause of Chen's offset: open.** Candidates are relative-flow tilt from their larger sideways drift, a real UGKS/DSMC pressure difference near broadside, or a torque reference difference.

### Final Kn = 0.1 coupling-step series (2026-12-19)

`KN_0.1_RC_C50` (1e-6 s) completed on 2026-12-18 (12.4 h). `ellipse_vs_chen_*`, `ellipse_rotation` and the trajectory movie now show `1_rc10` / `0.1_rc50` (Stage 2 removal, 1e-6 s).

`ellipse_convergence`:

| | 1e-5 s | 5e-6 s | 1e-6 s | ratio (1.8 = first order) | step → 0 | Chen |
|---|---|---|---|---|---|---|
| θ peak 1 [deg] | 95.61 | 92.50 | 90.14 | 1.76 | 89.55 | 86.31 |
| θ trough [deg] | −12.33 | −5.12 | −0.31 | 1.67 | 0.90 | 0.17 |
| θ peak 2 [deg] | 110.81 | 97.86 | 90.45 | 1.57 | 88.59 | 81.80 |
| F_x 2–4 ms [N/m] | 2.356 | 2.425 | 2.478 | 1.76 | 2.491 | 2.503 |
| F_x 4–6 ms [N/m] | 2.603 | 2.626 | 2.647 | 1.90 | 2.652 | 2.649 |
| t peak 2 [ms] | 10.45 | 9.86 | 9.60 | 1.45 | 9.53 | 9.68 |

At 1e-6 s, mean F_x over 0–13 ms is −0.4% against Chen (−6.1% at 1e-5 s).

The torque comparison over the full 13 ms gives impulse ratios 1.02 / 1.07 / 1.09 / 1.12 per half-cycle; the double-integration self-check agrees within 1.3°.
