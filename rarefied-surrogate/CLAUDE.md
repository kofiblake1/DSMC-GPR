# rarefied-surrogate

GP surrogate that learns Hermite coefficients correcting Navier–Stokes (AERO-F) wall states toward DSMC (SPARTA)
distributions, to reproduce surface fluxes (Cp, Cf, Ch) in rarefied flow. This directory is the active project
within the DSMC-GPR repository; paths below are relative to it.

## Start here

- **Project status, data map, conventions, open items:**
  `docs/handoffs/campaign_v2_status_and_analysis.md`.
- **Decisions:** `docs/decisions/DECISIONS.md`.
- **Archived campaign data (Oak):** `docs/archive/campaign_v2_oak.md`, which covers where the permanent copy is,
  what each tar holds, and how to restore it. The `$SCRATCH` copy is temporary.
- **Coupled DSMC-FEM (SPARTA + AERO-S) validation cases** live outside this directory: the shock-driven ellipse
  against Chen et al. 2012 is in `../docs/handoffs/ellipse_validation.md`; the beam lock-in campaign is in
  `$SCRATCH/DSMC_FEM_VALIDATION_P1/BEAM_LOCKIN/PHASE_6_LOCKIN/README_CAMPAIGN.md` (copy on Oak).
- **Figures:** read `docs/figures/README.md` before making or changing any figure.
  - It covers the style file (`src/rarefied/plotting/rarefied.mplstyle`), `use_style()` and `save()` (always .svg and
    .png), the shared `pairplot()`, and the labelling, scale and colour conventions.
  - Add every new figure to its index.

## Environment (Sherlock)

- Read `/etc/agents/AGENTS.md` at the start of every session and after any context compaction.
- `source env.sh` sets up Python, `src/` on `PYTHONPATH`, LaTeX for figures, and the solver binaries.
- Login nodes are for light work only.
  - Campaign and GP compute go on `-p cfarhat` with an explicit time limit.
  - Short one-off renders go on `srun -p dev`.
- Campaign data is in `$SCRATCH/air_campaign_v2`, which is purged after 90 days without modification. The
  permanent copy is on Oak (`docs/archive/campaign_v2_oak.md`).
