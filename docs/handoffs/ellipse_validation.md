# Shock-driven ellipse: SPARTA + AERO-S validation against Chen et al. (2012)

Start here to understand, reproduce, or extend the ellipse validation of the coupled DSMC-FEM solver. The work ran
from 2026-12-14 to 2026-12-19 and is complete.

- Figure-by-figure results and the chronological log are in `docs/figures/ellipse/README.md`.
- The beam lock-in case has its own README: `$SCRATCH/DSMC_FEM_VALIDATION_P1/BEAM_LOCKIN/PHASE_6_LOCKIN/README_CAMPAIGN.md`
  (a copy is in `campaign_setup.tar.gz` on Oak).

## What is validated

Chen, Xu, Lee & Cai, J. Comput. Phys. 231 (2012) 6643 (`docs/papers/shock_driven_ellipse.pdf`) is the reference
(UGKS, a BGK-type kinetic scheme).
- **Case.** A free rigid ellipse in argon is hit by a Mach 3 shock and then flies freely. The ellipse has a = 0.01 m,
  b = 0.005 m, density 1 kg/m³ (m = 1.5708e-4 kg/m, I_z = 4.909e-9 kg m²/m), with its long axis initially at 45° to
  the flow.
- **Compared quantities.** Streamwise force F_x(t) (their Fig. 13), torque M_z(t) (Fig. 14) and center trajectory
  y_c(x_c) (Fig. 12), at Kn = 1 and Kn = 0.1.
- **Not compared.** Chen also has Kn = 0.001, which we never ran.
- **Derived rotation.** Chen do not plot θ(t). We get it by integrating their torque twice
  (`scripts/ellipse_figures/ellipse_kin.py`).

**Final result** (SPARTA with Stage 2 particle treatment, body frame, coupling step 1e-6 s):

| | Kn = 1 (0–3.57 ms) | Kn = 0.1 (0–13 ms) |
|---|---|---|
| mean F_x vs Chen | +0.3% | −0.4% |
| trajectory | within ~0.1 mm (slope −0.213 vs −0.207) | same shape; second dip 1.6 mm shallower; end y_c +0.2 vs −4.7 mm after 1.38 m |
| torque | ~5% above Chen early, equal by 3.5 ms | 6–12% larger impulse per half-cycle; Chen's torque is offset at broadside (below) |
| θ extremes | 18.9° vs 18.0° at 3.57 ms | 90.1 / −0.3 / 90.4° vs Chen 86.3 / 0.2 / 81.8° |

- **Convergence.** The partitioned scheme is first order in the coupling step. Over 1e-5 / 5e-6 / 1e-6 s, the ratio
  (change 1e-5 → 1e-6) / (change 1e-5 → 5e-6) is 1.57–1.90 against 1.8 in theory (`ellipse_convergence`).
- **Coupling step matters at Kn = 0.1.** At 1e-5 s the rotation error was 9–29°. Use ≤ 1e-6 s, or check convergence,
  for tumbling bodies.
- **Remaining θ gap to Chen is not numerical.**
  - The double-integration self-check agrees within 1.3°, so the comparison method is not the cause.
  - Our torque crosses zero at θ = 45° (broadside) on every swing, as symmetry requires. Chen's crosses at 40–44° in
    both swing directions, which is an offset rather than damping. That offset is what makes their peaks decay.
  - Our aerodynamic stiffness is about 6% higher.
  - See `ellipse_torque_compare` and the README section "Torque compared directly with Chen".
- **Publication figures:** `docs/figures/ellipse/ellipse_publication_kn1` and `_kn01`.

## Solver changes this case needed (all now in the code)

1. **Nonlinear AERO-S.** Turn on `NONLINEAR` in `ShockEllipse`. Linear dynamics keep the moment arms at the reference
   attitude, which gives a spurious restoring torque −kθ with k = −Σ r₀·f. The summer runs had this.
2. **Wall velocity in reflections.** Use `surf_collide 1 diffuse 273 1.0 translate/custom aero_vel`. Plain `diffuse`
   ignores the per-surface velocity that `fix AERO_S` fills in.
3. **Freestream emitted on xlo, ylo, yhi** (`fix in emit/face Ar xlo ylo yhi twopass`).
4. **Translating body frame** (`fix AERO_S ... frame body Ar framefile EXAMPLE/frame.dat`, 2D only).
   - Why: the body travels 1.38 m at Kn = 0.1, so SPARTA follows it.
   - At each coupling step the frame takes the mean displacement of the coupled surface points. SPARTA shifts the
     surface back by it, and particle velocities, the stream velocity and emit are changed by the frame velocity
     increment.
   - AERO-S stays inertial: `gdisplac` is the lab-frame trajectory, and SPARTA fields are in the body frame.
   - `frame.dat` columns: `step t Xf Yf Vxf Vyf dVx dVy ntested ndeleted ncollided`.
   - Restart files do not store the frame state, so runs start fresh.
5. **Particle treatment after each surface move** (`fix AERO_S ... remove collide|inside|all`, default `collide`).
   - **Old behaviour (`all`).** A copy of SPARTA's `move_surf` deleted every particle in every cut cell at every move.
     This starved the wall: at Kn = 1, drag was −15% and lift −60% at a 1e-6 s coupling step. At Kn = 0.1 and 1e-5 s
     it damped the rotation by about 1°.
   - **Stage 1 (`inside`).** Delete only particles the moved surface encloses. The test is one in-flow reference point
     per cut cell (`Grid::point_outside_surfs`), then a ray-parity test against that cell's surfaces
     (`Grid::outside_surfs`), the same as `fix ablate` and `fix grid/check`. It works for lines and triangles.
   - **Stage 2 (`collide`, default).** A swept particle is moved just past the surface it crossed and given that wall
     collision with the surface's collision model. The collision is tallied into the surface computes, so its
     momentum reaches AERO-S.
   - The surface move is therefore applied at the start of the next DSMC step, not at the end of the coupling step:
     tallies are only live then. That is a one-step delay.
   - Cost: about 1% at a 1e-5 s coupling step and 13% at 1e-6 s at Kn = 1.
6. **Box offset.** `create_box` is shifted by (0.37, 0.61) cells so the body's center is not on a grid vertex. With
   Stage 2 this no longer changes results (the body-frame run without an offset matches), but the final decks keep it.

**Known limitations** (documented, not fixed):
- **Fully swept cells.** Particles in cells that end up entirely inside the body in one move are still deleted. At
  Kn = 0.1 that was up to about 13% of swept particles at 1e-5 s and about 4% at 5e-6 s, and negligible at 1e-6 s.
  Fix if needed: collide them against the nearest surface of a neighbouring cut cell.
- **Receding-wall leak (stock SPARTA).** `Update::move` excludes the just-hit surface for the rest of the step. A
  molecule re-emitted more slowly than a receding wall can therefore end up inside the body. The rate is about
  (v_wall / c)², estimated ≤ 0.03% of collisions here. With `fix grid/check` this shows as a few warnings per run.
- **Beam fix unchanged.** `fix AERO_S_beam` still uses the old removal. A port of Stage 2 is parked, never compiled,
  at `~/sparta-rarefied/src/fix_AERO_S_beam.{cpp,h}.stage2_untested`; its header says how to test it. The PHASE_6 beam
  results used the original. My estimate of the bias there: about 2% on the forces, uniform. That cannot produce the
  ~16% displacement-proportional stiffening behind the lock-in peak at f1/fs ≈ 0.93.

## Code and build

| component | where |
|---|---|
| SPARTA live build tree (used by all runs) | `~/sparta-20Jan2025` (`src/fix_AERO_S.{cpp,h}`; library `src/libsparta_mpi.so`) |
| pre-change copies | `~/sparta-20Jan2025/backup_pre_cutcell_20261216/` (original fix + libraries + `spa_mpi`; `fix_AERO_S.stage1.*`) |
| SPARTA fork (preservation) | `~/sparta-rarefied` = github `kofiblake1/sparta-for-aerof`. `src/fix_AERO_S.{cpp,h}` updated 2026-12-19 to the live version (body frame + Stage 1/2), **uncommitted** |
| coupler | `~/DSMC-GPR/SpartaAeroInterface/main` (links the live `libsparta_mpi.so`), AERO-S `~/aero-s/bin/aeros` (`Hetero.d/SpartaExchanger.C`) |
| rebuild SPARTA | inside a job: `cd ~ && bash ./compile_sparta.sh` (make mpi, mode=lib, mode=shlib; about 25 s). Batch wrapper: `$SCRATCH/build_logs/recompile_sparta.sbatch` (`sbatch --wait`). Never rebuild while a coupled job is running. 64-bit cell IDs (BIGBIG) |

## Runs

All runs are under `$SCRATCH/DSMC_FEM_VALIDATION_P1/ELLIPSE/` (archived on Oak, see below). Each holds `run_ellipse.sh`
(with a header saying what differs), `sparta_ellipse`, `config_ellipse.txt`, `ShockEllipse`, `ELLIPSE_sparta.txt`,
`ELLIPSE_mapping.txt`, `ELLIPSE_aero_struct.txt`, `circle_beam.top`, `argon.{species,vss}`, and outputs:
- `EXAMPLE/` holds `lift_drag.dat`, `frame.dat`, `log.sparta` and `grid_data.*`;
- `results_ellipse/` holds the AERO-S `gdisplac`, `gvelocit`, `dsmcforx`, `dsmcfory`, `strainvm` and `stressvm`;
- `postpro_ellipse/ellipse.exo`.

**Final runs:**

| run | Kn | coupling | resources | wall time |
|---|---|---|---|---|
| `KN_1.0_RC_C10` | 1 | 10 steps = 1e-6 s | 1 node | 19.5 min |
| `KN_1.0_RC_C100`, `_C50` | 1 | 1e-5, 5e-6 s | 1 node | ~15–17 min |
| `KN_0.1_RC_C500` | 0.1 | 500 steps = 1e-5 s | 20 nodes | 11.9 h |
| `KN_0.1_RC_C250` | 0.1 | 5e-6 s | 20 nodes | 12.1 h |
| `KN_0.1_RC_C50` | 0.1 | 50 steps = 1e-6 s | 20 nodes, `--mem=64G` | 12.4 h |

**Deck parameters:**

| | Kn = 1 | Kn = 0.1 |
|---|---|---|
| box (x, y) | 0.2 × 0.2 m, offset (0.37, 0.61) cells | same |
| grid | `create_grid 20 20 1 levels 2 subset 2 * * * 20 20 1` → 400², dx 5e-4 m | `... 125 125 1` → 2500², dx 8e-5 m |
| dt / steps | 1e-7 s / 40,000 (4 ms) | 2e-8 s / 650,000 (13 ms) |
| gas | Ar, nrho 1.2944e20, fnum 1e12, VSS file with α = 1.0 (= VHS) | nrho 1.2944e21, fnum 2.5e11 |
| post-shock stream | vstream 1538.73 m/s, T 273 K, emit xlo/ylo/yhi | same |
| wall | `diffuse 273 1.0 translate/custom aero_vel` | same |
| AERO-S | `NONLINEAR`, `MECH 0.25 0.50 0.5 0.5`, `TIME <coupling> <coupling> <t_end>` | same |

**The coupling step must be set consistently in four places:**
- the `ave/surf` window (`fix sp ave/surf all 1 N N`);
- `fix couple AERO_S all 273 N N ...`;
- AERO-S `TIME dt_c dt_c t_end`, with dt_c = N × dt;
- `config_ellipse.txt` `Nrepeat_surf` / `Nfreq_surf` = N.

To make a new coupling-step variant, copy a final run directory and change those four (see the diff between
`KN_0.1_RC_C500` and `KN_0.1_RC_C50`). Submit with `sbatch run_ellipse.sh`. The script runs 1 AERO-S rank plus the
rest SPARTA, then `xp2exo`.

**Supporting tests (all done; kept for provenance):**
- `KN_1.0_NL` (nonlinear fix), `_TC` (wall velocity), `_BF` (body frame), `_BF_OFF` (offset), seed replicates
  `_s1111` / `_s7777`, and `_C50` / `_C10` coupling steps on the old removal.
- `KN_1.0_RI_*`: Stage 1 at three steps plus a grid/check run.
- `KN_1.0_RA_C100`: `remove all` regression, bit-identical to the old code.
- `KN_1.0_RC_*`: Stage 2, plus grid/check runs.
- `KN_1.0_TC_R{C,I}_C100`: inertial frame. With Stage 2 it equals the body frame.
- `KN_1.0_BF0_RC_C100`: no box offset.
- `KN_0.1_NL_BF`: old-removal 1e-5 s production.
- `_HALFDT`: 5e-6 s, to 7 ms.
- `_VSS`: true VSS α = 1.4, to 4.5 ms. It is identical within 0.05%, so the collision model is irrelevant here.
- `_C50`: cancelled, empty.
- `KN_1.0_BF_DEBUG` and `KN_1.0_ALIGN` are diagnostics and can be deleted.
- `KN_0.1` and `KN_1.0` are the summer runs, with linear AERO-S.

## Analysis pipeline

```
source ~/DSMC-GPR/rarefied-surrogate/env.sh
python3 ~/DSMC-GPR/scripts/ellipse_figures/ellipse_data.py      # all runs in RUNS -> docs/figures/ellipse/data/*.csv
python3 ~/DSMC-GPR/scripts/ellipse_figures/fig_ellipse_publication.py   # and the other fig_*.py, movie_*.py
```

Run renders on `srun -p dev`, not on a login node.

- **`ellipse_data.py`** maps tags to run directories (`RUNS`; final tags `1_rc10`, `0.1_rc50`). For each run it
  writes:
  - `dsmcfem_kn<tag>.csv`: t, F_x, F_y from `lift_drag.dat`, plus the rigid fit interpolated to those times;
  - `_rigid.csv`: a least-squares rigid fit of `gdisplac` (center, θ);
  - `_loads.csv`: AERO-S applied nodal loads and the torque about the current mass center.

  To extract a single run, set `E.RUNS = {tag: E.RUNS[tag]}` before `E.main()`.
- **Chen data** comes from `digitize_chen2012.py`, which reads the PDF's vector paths (needs
  `ml system poppler/0.47.0` after `env.sh`).
- **Figures.** The index, including which runs each figure shows, is in `docs/figures/ellipse/README.md`. Style
  follows `rarefied-surrogate/docs/figures/README.md`.
- **Key scripts:**
  - `fig_ellipse_publication.py`: the paper figures;
  - `fig_ellipse_convergence.py`: coupling-step convergence;
  - `fig_ellipse_torque_compare.py`: torque against Chen;
  - `fig_ellipse_kn01_removal_fix.py` and `fig_ellipse_removal_fix.py`: old against new particle treatment;
  - `fig_ellipse_vs_chen.py` and `fig_ellipse_rotation.py`;
  - `movie_ellipse_trajectory.py`.

## Archive (Oak)

`$OAK/kofib/DSMC_FEM_VALIDATION_P1/ELLIPSE_2026-12/`, written by
`$SCRATCH/DSMC_FEM_VALIDATION_P1/ELLIPSE/scripts/archive_ellipse.sbatch`:

| file | content |
|---|---|
| `runs/<run>.tar.gz` | every run directory except regenerable output (`grid_data.*`, `restart.a/b`, `initial.grid`, `refined_grid`); member counts checked in `runs/VERIFY_<date>.tsv` |
| `ELLIPSE_manifest_<date>.tsv.gz`, `ELLIPSE_symlinks_<date>.tsv` | every path (including excluded files) with size and date; symlink targets |
| `ELLIPSE_campaign_setup_<date>.tar.gz` | `scripts/` and this README (as `README_ELLIPSE.md`) |
| `ELLIPSE_analysis_<date>.tar.gz` | `scripts/ellipse_figures/` and `docs/figures/ellipse/` (CSVs, figures) |
| `ELLIPSE_sparta_fix_AERO_S_<date>.tar.gz` | `fix_AERO_S*.{cpp,h}` as used, plus the pre-change backups |

The grid dumps (field data, about 350 GB) are not archived; rerun a deck to regenerate them. The summer-wide P1 files
(`DSMC_FEM_VALIDATION_P1_inputs_2026-11-04.tar.gz`, manifests, `README_DSMC_FEM_VALIDATION_P1.md`) are copied from
`$HOME/archives` to `$OAK/kofib/DSMC_FEM_VALIDATION_P1/`.

To restore a run:
```
tar -xzf $OAK/kofib/DSMC_FEM_VALIDATION_P1/ELLIPSE_2026-12/runs/KN_0.1_RC_C50.tar.gz
```
Then point `ellipse_data.py` `RUNS` at it.
