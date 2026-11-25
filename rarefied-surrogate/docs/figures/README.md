# Figures: style guide and index

Standards for every figure in this project (paper and exploratory). Set up 2026-11-11/12; the style is v1 and meant
to grow. Change the style file, not individual scripts, when a convention should apply everywhere.

## Style file and helpers

- **Style:** `src/rarefied/plotting/rarefied.mplstyle`. It sets:
  - LaTeX text: `text.usetex`, with amsmath/amssymb in the preamble;
  - serif Computer Modern;
  - inward ticks;
  - grid on (0.5 pt);
  - line width 0.8;
  - ColorBrewer **Set1** colour cycle;
  - `savefig.bbox: tight`.
- **Apply it** with `rarefied.plotting.use_style()`. Never set rcParams ad hoc in a script for things the style
  covers. (The older `scripts/plot_*.py` predate the style and use their own palette.)
- **Save with `rarefied.plotting.save(fig, stem)`.** It always writes **both `stem.svg` and `stem.png`**: SVG for
  editing and full quality, PNG for quick viewing. PNG is 300 dpi by default; pass `dpi=150` for very large figures.
- **LaTeX:** `source env.sh` loads `texlive/2019` (Sherlock). Without it, every figure fails at the first label.
  - With usetex, SVG text is drawn as paths, not editable text.
- **Pairplots:** `rarefied.plotting.pairplot.pairplot(X, params, groups=..., order=...)`.
  - `params` is a list of `(key, label, scale)`; the scale is `"linear"`, `"log"` or `("symlog", linthresh)`.
  - Each variable has one range and tick set, shared by its row and column; ticks are sparse (about 3–4).
  - The diagonal shows histograms; with `groups`, there is one step histogram per group.
  - With `groups`, colour follows the order of `order`, and a legend sits above the grid.
  - The grid is off in pairplots only.

## Conventions

- **Axis labels:** the variable's name on the first line(s), then its symbol and units, e.g.
  `"Wall temperature\n" r"$T_w$ [K]"`.
  - Wrap long names so labels fit the panel. Use compact symbols for gradients, e.g. `$L\,\partial_n T/T_\infty$`.
- **Grid:** on by default (from the style); turn it off per figure where it clutters, as the pairplots do.
- **Scales:**
  - log for positive quantities spanning more than about 2 decades (Kn, Re, n_w/n∞, pressures, λ_w/L, Kn_GLL);
  - symlog for two-signed, heavy-tailed ones (wall gradients, κL, Cp, Cf, Ch).
  - Choose them per variable and check the figure. The automatic rule in `fig_all_inputs_pairplot.py` missed
    ∂u_t/∂n, ∂p/∂s and Ch, which are now set by hand.
- **Shape-family colours:** fixed order `biconvex, c_blob, diamond, diamond_sharp, ellipse, fourier_blob, naca4,
  superellipse` (`FAMILIES` in `fig_all_inputs_pairplot.py`), so a family keeps its colour in any subset.
  - Set1's 6th colour (fourier_blob) is a pale yellow.
- **Data conventions in station plots:**
  - signed tangential inputs (u_slip, ∂u_t/∂n, ∂p/∂s, ∂T/∂s, **Cf**) are flow-aligned: multiplied by sign(u_slip);
  - **surface distributions** (Cp, Cf, Ch around the body) show Cf as the shear in the local flow direction,
    −sign(u_slip)·Cf_station. The station convention is Cf = −τ_w/q, negative where the gas drags the wall along
    the flow, so this is positive for attached flow and negative where the near-wall flow reverses. It is the sign
    readers expect in an aerodynamic Cf plot; the inputs keep the sign(u_slip) form above;
  - **position around the body:** wall distance from the leading edge, s/S ∈ [−½, ½]. S is the perimeter and the
    leading edge is the most upstream wall point. s/S is positive over the upper surface, and the curves run
    continuously around any wall, concave ones included. The angle about the centroid folds back on c_blob, so it is
    only an option.
    - **Body thumbnails:** a dot marks the leading edge; an arrow shows the +s direction.
    - **Line styles:** DSMC solid black (the reference), NS faded dashed black, GP solid blue with its 95 % band.
  - stations are filtered to density ratio < 10 with a usable target (see
    `docs/handoffs/campaign_v2_status_and_analysis.md` §4).
- **Big scatter plots:** `rasterized=True` inside the SVG, so axes and text stay vector but the file stays small.

## Where things go

- **One script per figure:** `scripts/figures/fig_<name>.py`, writing `docs/figures/<name>.{svg,png}` by default.
  The docstring says what is plotted, the filter, and the scales.
- **Shared plotting code:** `src/rarefied/plotting/`.
- **Where to run:** small figures run on a login node. Figures taking more than a few minutes (the 27-input
  pairplots, about 3–5 min) run on the dev partition:

  ```
  srun -p dev -c 2 --mem=16G -t 00:30:00 bash -c 'source env.sh; python3 scripts/figures/fig_<name>.py'
  ```

## Index

| figure | script | content | use |
|---|---|---|---|
| `campaign_pairplot` | `fig_campaign_pairplot.py` | design: M∞, h, T_w, Kn, all 250 cases | paper |
| `inputs_pairplot` | `fig_inputs_pairplot.py` | 12 selected GP inputs, training stations | paper / review |
| `all_inputs_pairplot` | `fig_all_inputs_pairplot.py` | all 27 inputs, coloured by shape family | exploratory |
| `all_inputs_pairplot_round` | same, `--families c_blob ellipse fourier_blob superellipse` | round shapes | exploratory |
| `all_inputs_pairplot_round_no_cblob` | same, `--families ellipse fourier_blob superellipse` | round shapes without c_blob | exploratory |
| `gp_parity_<tag>` | `fig_gp_parity.py --tag <tag>` | GP vs DSMC for the 12 targets, held-out stations, coloured by family | paper |
| `gp_surface_fluxes_<tag>` | `fig_gp_surface_fluxes.py --tag <tag>` | Cp, Cf, Ch against s/S around the body of held-out cases, one per family, with body thumbnails: DSMC, NS, GP ± 95 % | paper |
| per-case surface fluxes | `fig_gp_surface_fluxes.py --tag <tag> --per-case` | the same for every held-out case, in `$SCRATCH/air_campaign_v2/gp/<tag>/fluxes/cases/` | exploratory |
| `gp_surface_fluxes_<tag>_nogrid` | same, `--no-grid` | the same cases without grid lines | paper (candidate) |
| `gp_surface_fluxes_<tag>_best_nogrid` | same, `--no-grid --pick best` | per family, the held-out case with the lowest GP error (mean of the Cp/Cf/Ch median station error) | paper (best case; pair with the median-Kn set) |
| `case_fields_stations` | `fig_case_fields_stations.py [--case c039_fourier_blob_16]` (dev partition, ~30 s) | NS vs DSMC pressure p/p∞ around one body, side by side, with the 30 surface stations (dots at full scale, true-thickness strips in the stagnation inset) | paper (data-generation figure) |
| `gp_surface_fluxes_final_all[_nogrid\|_best_nogrid]_landscape` | same, `--ncol 8` | the 8 families in one row (titles on three lines, wider column spacing) | paper (landscape) |
| `case_meshes_full`, `case_meshes_closeup` | `fig_case_meshes.py [--case c039_fourier_blob_16]` (dev partition, ~30 s) | final AERO-F (z = 0 plane triangles) and SPARTA (adapted grid, cells decoded from the cell IDs) meshes side by side: whole domains; then the pressure-figure window with stations and the stagnation inset | paper (data-generation figure) |
| `shape_families` | `fig_shape_families.py` | one example body per shape family (7 panels; the "diamond" panel is a sharp diamond, c148), thumbnail style, 4 + 3 tall layout | paper (geometry overview) |
| `design_shapes` | `fig_design_shapes.py` | campaign design pairplot (M∞, h, T_w, Kn; 250 cases) coloured by shape family, with the 7 example bodies filled in their family colour as the key (sharp diamonds coloured as diamond) | paper (design + geometry) |
| `gp_surface_fluxes_final_all[_best]_nogrid_nosharp` | same, `--no-grid [--pick best] --exclude-families diamond_sharp --rows 3 4` | the 7 families without sharp diamonds, 3 on top (centred) and 4 below | paper |
