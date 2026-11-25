# Campaign v2 archive on Oak

The permanent copy of air campaign v2 (DECISIONS M24; `docs/handoffs/campaign_v2_status_and_analysis.md`). The working
copy in `$SCRATCH/air_campaign_v2` is purged 90 days after its last modification: early February 2027 for the oldest
files. **After that, Oak is the only copy.**

**If you are an agent on Sherlock:** read `/etc/agents/AGENTS.md` first. Restores and large copies run in a Slurm job,
not on a login node.

## Where

`$OAK/kofib/DSMC-GPR/rarefied-surrogate/air_campaign_v2/` (`$OAK` = `/oak/stanford/groups/cfarhat`)

| path | content |
|---|---|
| `MANIFEST.json` | every tar: size, MD5 and member count; all verified at write time |
| `campaign.tar` (+ `.manifest.json`) | `ledger.json`, `gp/` (final GP models, test predictions, fluxes, logs), `jobs/`, `figures/`, `excluded_stubs/` |
| `cases/<case>.tier1.tar` (+ `.manifest.json`) | the irreplaceable data of one case |
| `cases/<case>.tier2.tar` (+ `.manifest.json`) | the expensive-to-regenerate data of one case |

- **Paths inside the tars** are relative to the campaign root (`sparta/<case>/…`, `aerof/<case>/…`). Extracting into
  an empty directory therefore rebuilds the scratch layout that the repo's scripts expect (`--root <that directory>`).
- **Case manifests:** each `<case>.<tier>.tar.manifest.json` lists every member with its size.
- **Written by** `scripts/archive_campaign.py` (job 53693406, 2026-11-25).
- **Written:** 2026-11-25 in 13 min. 500 tars, **473.4 GB** (441 GiB), all verified at write time:
  - **tier 1:** 250 tars, 120.5 GB;
  - **tier 2:** 249 tars, 352.9 GB (c095, the unusable geometry that never ran, has no solver output and so no
    tier 2);
  - **campaign.tar:** about 50 MB.
- **Spot check:** the MD5 of `c039_fourier_blob_16.tier1.tar` re-read from Oak matches `MANIFEST.json`.
- **Contents of each tier:** exactly as defined in `classify()` in that script.

## What is in each tier

**Tier 1: irreplaceable; enough to reproduce every target and every published number.**
- **SPARTA, `sparta/<case>/`:**
  - stage-3 velocity histograms `out/stage3_00_thin/hist_{N2,O2}.<step>.bin`, all 10 batch-means blocks;
  - `stations.json`, `stations.txt`, `stations.png`;
  - stage-3 surface dumps `surf.*.dump` (the DSMC wall truth behind `rot_check` and the gates);
  - `forces.dat` and logs;
  - `case.json` and `case_gas.json`, the `.surf` geometry, species and VSS files, decks `in.stage*`, sizing JSON.
- **AERO-F, `aerof/<case>/`:**
  - `targets.json`, `targets_noise.json`, `cfd_stations.json`, `cfd_wall_nodes.npz`;
  - `gates.json`, `rot_test.json`, `case.json`;
  - decks `FluidFileABL*` and `run_aerof.sbatch`;
  - solver logs (`log_step*.out`, `results/LiftandDrag.out`, `results/Residual.out`);
  - the mesh records (`.geo`, `.curve`, `.record.json`, gmsh and sower logs, quality, PNG), the structural mesh
    files and the station PNGs.

**Tier 2: expensive to regenerate (would mean rerunning a solver).**
- **SPARTA:**
  - restarts `stage1.restart`, `stage2/stage2.restart`, `stage2b/stage2b.restart`;
  - stage-3 grid dumps `out/stage3_00_thin/grid.*.dump` (the DSMC flow fields; `fig_case_fields_stations.py`).
- **AERO-F:**
  - the mesh `sources/<case>.top`;
  - the partitioned mesh `data/` (`fluidmodel.*`, needed to use the restart);
  - the converged restart `simulations/<case>/references/` (`Solution.bin1`, `DEFAULT.LIM1`);
  - `simulations/<case>/postpro/<field>.laststep.xpost`.
- **The `.laststep.xpost` files:**
  - each holds the converged (last) output step of the original `<field>.xpost`, with the header and that one block;
  - the originals held about 18 steps;
  - `rarefied.aerof.stations.read_xpost_last` reads them unchanged;
  - checked identical to the original's last step on c039.
- **Renaming after a restore:** scripts that open `postpro/<field>.xpost` need the file renamed back, or a symlink.

**Not archived, and how to regenerate it:**

| item | size | regenerate with |
|---|---|---|
| `*.exo` | 311 GB | `xp2exo` from the xpost files (`postpro.sh`) |
| `results/*.bin1` | 250 GB | rerun AERO-F from `references/`; the last-step fields are already in the `.laststep.xpost` files |
| xpost history steps before the last | about 630 GB | not needed. Residual and drag histories are in `results/Residual.out` and `LiftandDrag.out` (tier 1) |
| builder copies under `aerof/<case>/<case>/` (`.top`, `.msh`, `.msh1`, `_outer.msh`, `.top.dec.*`, `.dec1`) and `sources/*.top.dec.*` | about 140 GB | duplicates of `sources/*.top` and `data/`; partitions with sower |
| SPARTA stage 1–2b grid and surface dumps | 2 GB | transient pre-sampling states; rerun from the restarts |

## Restoring

Run inside a job, for example `srun -p dev -c 2 -t 01:00:00 …`, or an sbatch on cfarhat for many cases.

```
A=$OAK/kofib/DSMC-GPR/rarefied-surrogate/air_campaign_v2
mkdir -p $SCRATCH/air_campaign_v2_restore && cd $SCRATCH/air_campaign_v2_restore
tar -xf $A/campaign.tar                                    # ledger.json, gp/, ...
tar -xf $A/cases/c039_fourier_blob_16.tier1.tar            # one case's targets, histograms, ...
tar -xf $A/cases/c039_fourier_blob_16.tier1.tar aerof/c039_fourier_blob_16/targets.json   # a single file
md5sum $A/cases/c039_fourier_blob_16.tier1.tar             # compare with MANIFEST.json
```

- **GP and figure scripts:** they take `--root`, so point them at the restore directory.
- **Data needed by each consumer:**

  | consumer | needs |
  |---|---|
  | `gp_train.py` | tier 1 (`targets.json`, `cfd_stations.json`, case files, `ledger.json`) |
  | `gp_fluxes.py` | tier 1 plus `campaign.tar` (`gp/`) |
  | field and mesh figures | tier 2 |

## Other scratch roots (not in this archive)

- `$SCRATCH/air_validation_v1_240`: 115 GB, the 11 validation cases with the final recipe. Worth archiving the same
  way (`archive_campaign.py --src … --dest …`).
- `$SCRATCH/air_campaign_v1`: 36 GB, the cancelled first campaign. Not archived.
