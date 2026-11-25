#!/usr/bin/env python3
"""Figure: Cp, Cf and Ch around the body of held-out cases: DSMC, NS and the GP surrogate.

    source env.sh
    python3 scripts/figures/fig_gp_surface_fluxes.py --tag final_smooth4
    python3 scripts/figures/fig_gp_surface_fluxes.py --tag final_all --cases c027_ellipse_17 c011_diamond_sharp_3
    python3 scripts/figures/fig_gp_surface_fluxes.py --tag final_all --per-case   # one figure per held-out case

Reads <root>/gp/<tag>/fluxes/fluxes.npz (scripts/gp_fluxes.py). Every held-out case was left out of training
entirely (case-name hash split, scripts/gp_train.py).

- **Columns:** one case each, at most four per row (more cases wrap to further rows). By default this is one
  held-out case per shape family: the one with the median Kn of that family's held-out cases, or with
  `--pick best` the one with the lowest GP error (the mean over Cp, Cf, Ch of the median station error, % of the
  case's peak).
- **y range:** set by DSMC and the GP band. A Navier-Stokes spike far beyond it (a single station at a sharp
  leading edge, Cp up to about 10) is clipped and the panel is marked "NS off scale".
- **Rows:** a thumbnail of the body (flow from the left; dot = the leading edge, s/S = 0; small arrow = the
  direction of increasing s, over the upper surface), then Cp, Cf and Ch around the body.
- **Abscissa**, `--abscissa arc` (default): wall distance from the leading edge, s/S in [-1/2, 1/2].
  - S is the perimeter; the leading edge is the most upstream wall point.
  - s/S is positive over the upper surface and negative over the lower one, meeting at the base (+-1/2).
  - It is continuous around any wall, concave ones included.
  - `--abscissa centroid` gives the angle about the centroid [deg] (0 facing upstream), which folds back on a
    concave wall (c_blob).
- **Sources:**
  - DSMC: station histogram moments, solid black, the reference solution;
  - NS: uncorrected CFD wall values, faded dashed black;
  - GP: 12 GPs through the diffuse-wall closure, solid blue, with a 95 % Monte Carlo band.
- **Coverage:** the GP is drawn only where it predicts (density ratio < 10); DSMC and NS are drawn at every station.
- **Cf** is the shear in the local flow direction, -sign(u_slip) x Cf_station (station convention
  Cf = -tau_w/q), so it is positive for attached flow (docs/figures/README.md). All axes are linear.

Writes <out>.svg and <out>.png (default docs/figures/gp_surface_fluxes_<tag>); with --per-case, one figure per
held-out case in <root>/gp/<tag>/fluxes/cases/.
"""

import argparse
import json
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rarefied.plotting import save, use_style  # noqa: E402
from rarefied.sparta import stage2  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
QUANTITIES = [("Cp", "Pressure\ncoefficient\n" r"$C_p$"),
              ("Cf", "Skin friction\ncoefficient\n" r"$C_f$"),
              ("Ch", "Heat transfer\ncoefficient\n" r"$C_h$")]
ABSCISSA = {"arc": "s_S", "centroid": "phi"}                      # --abscissa -> abscissa column
LABEL = {"s_S": "Wall distance from leading edge\n" r"$s/S$",
         "phi": "Angle about centroid\n" r"$\phi$ [deg]"}
LIMITS = {"s_S": (-0.5, 0.5, [-0.5, -0.25, 0, 0.25, 0.5], 60 / 360), "phi": (-180, 180, [-180, -90, 0, 90, 180], 60)}


def colours():
    """DSMC black, NS faded black, GP blue (Set1, the style's colour cycle)."""
    cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    return {"ns": "k", "gp": cycle[1], "dsmc": "k"}


STYLE = {"dsmc": {"lw": 1.4, "ls": "-"}, "ns": {"lw": 1.0, "ls": "--", "alpha": 0.45}, "gp": {"lw": 1.3, "ls": "-"}}


def ordered(G, key):
    """Station indices sorted by the abscissa, with a NaN break wherever consecutive stations are more than 60 deg
    (1/6 of the wall) apart, i.e. at the wrap at the base. Returns (x, index list or -1 for a break)."""
    o = np.argsort(G[key])
    x = G[key][o]
    idx, xs = [], []
    for n, (i, v) in enumerate(zip(o, x)):
        if n and v - x[n - 1] > LIMITS[key][3]:
            idx.append(-1)
            xs.append(np.nan)
        idx.append(i)
        xs.append(v)
    return np.array(xs), np.array(idx)


def take(v, idx):
    return np.where(idx >= 0, v[np.maximum(idx, 0)], np.nan)


def outline(root, case):
    D = os.path.join(root, "sparta", case)
    return stage2.read_surf(os.path.join(D, json.load(open(os.path.join(D, "case_gas.json")))["surf"]))


def plot_case(axes, F, case, root, C, key, narrow=False):
    """axes: [thumbnail, Cp, Cf, Ch] for one case."""
    m = F["case"] == case
    G = {k: F[k][m] for k in F}
    G["s_S"] = G["phi_s"] / 360.0
    P = outline(root, case)
    x_le, chord = P[:, 0].min(), np.ptp(P[:, 0])
    ax = axes[0]                                                    # thumbnail of the body, flow from the left
    Q = (np.vstack([P, P[:1]]) - [x_le, 0]) / chord
    ax.fill(*Q.T, color="0.9", lw=0)
    ax.plot(*Q.T, color="k", lw=0.8)
    # leading edge (s/S = 0) and the direction of increasing s along the upper surface
    xy = lambda i: (G["x_c"][i], G["y"][i] / chord)
    near = lambda v: int(np.argmin(np.abs(G["s_S"] - v)))
    ax.plot(*xy(near(0.0)), "o", ms=3.5, color="k", zorder=3)
    ax.annotate("", xy=xy(near(0.16)), xytext=xy(near(0.08)), zorder=3,
                arrowprops={"arrowstyle": "-|>", "lw": 0.9, "color": C["gp"], "shrinkA": 0, "shrinkB": 0,
                            "mutation_scale": 8})
    y_mid = 0.5 * (P[:, 1].min() + P[:, 1].max()) / chord
    ax.annotate("", xy=(-0.08, y_mid), xytext=(-0.45, y_mid), arrowprops={"arrowstyle": "->", "lw": 0.8})
    ax.set_xlim(-0.5, 1.05)
    ax.set_aspect("equal", adjustable="datalim")                    # the box keeps its size: titles line up
    ax.axis("off")

    x, idx = ordered(G, key)
    for ax, (q, label) in zip(axes[1:], QUANTITIES):
        sign = -take(G["flow_sign"], idx) if q == "Cf" else 1.0
        gp, sd = sign * take(G[q + "_gp"], idx), take(G[q + "_gp_sd"], idx)
        ax.fill_between(x, gp - 1.96 * sd, gp + 1.96 * sd, color=C["gp"], alpha=0.25, lw=0)
        ax.plot(x, sign * take(G[q + "_ns"], idx), color=C["ns"], **STYLE["ns"])
        ax.plot(x, gp, color=C["gp"], **STYLE["gp"])
        ax.plot(x, sign * take(G[q + "_dsmc"], idx), color=C["dsmc"], **STYLE["dsmc"])
        clip_to_data(ax, [sign * take(G[q + "_ns"], idx)],
                     [sign * take(G[q + "_dsmc"], idx), gp - 1.96 * sd, gp + 1.96 * sd])
        lo, hi, ticks, _ = LIMITS[key]
        ax.set_xlim(lo, hi)
        ax.set_xticks(ticks)
    axes[-1].set_xlabel(LABEL[key])
    if key == "s_S":                                                # which side of the abscissa is which surface
        for xa, text, ha in ((0.02, "lower", "left"), (0.98, "upper", "right")):
            axes[1].text(xa, 0.97, text, transform=axes[1].transAxes, ha=ha, va="top", fontsize=7, color="0.35")
    fam = str(G["family"][0]).replace("_", r"\_")
    sep = "\n" if narrow else ", "                                  # narrow columns: conditions on a 3rd line
    axes[0].set_title(r"%s" "\n" r"$\mathbf{Kn=%.3g}$%s$M_\infty=%.2g$, $T_w=%.0f$ K"
                      % (fam, G["kn"][0], sep, G["mach"][0], G["T_wall"][0]), fontsize=9)


def legend(fig, C):
    handles = [Line2D([], [], color=C["dsmc"], **STYLE["dsmc"], label="DSMC"),
               Line2D([], [], color=C["ns"], **STYLE["ns"], label="Navier--Stokes"),
               Line2D([], [], color=C["gp"], **STYLE["gp"], label="GP surrogate"),
               Patch(color=C["gp"], alpha=0.25, lw=0, label=r"GP 95\,\% band")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False)


def clip_to_data(ax, ns_lines, keep):
    """y range from the DSMC line and the GP band (+10 % margin). A Navier-Stokes spike beyond it (one station at a
    sharp leading edge can reach Cp ~ 10) is clipped and marked, so it does not flatten the curves being compared."""
    y = np.concatenate([np.ravel(v) for v in keep])
    y = y[np.isfinite(y)]
    lo, hi = y.min(), y.max()
    pad = 0.1 * (hi - lo or 1.0)
    lo, hi = lo - pad, hi + pad
    ns = np.concatenate([np.ravel(v) for v in ns_lines])
    ns = ns[np.isfinite(ns)]
    if ns.size and (ns.max() > hi + 0.5 * (hi - lo) or ns.min() < lo - 0.5 * (hi - lo)):
        ax.set_ylim(lo, hi)
        ax.text(0.5, 0.97, "NS off scale", transform=ax.transAxes, ha="center", va="top", fontsize=7, color="0.35")


def figure(F, cases, root, C, key, grid=True, ncol_max=4, col_w=2.6, row_h=1.9, rows=None):
    """One column per case, at most ncol_max per row of cases (more cases wrap to further rows). rows: optional
    list of cases per row (e.g. [3, 4]); a row with fewer cases than the widest is centred, at the same panel width."""
    h0 = 0.9                                                        # height of the body thumbnails [in]
    if rows is None:
        n = min(ncol_max, len(cases))
        rows = [n] * (len(cases) // n) + ([len(cases) % n] if len(cases) % n else [])
    if sum(rows) != len(cases):
        raise ValueError("--rows %s does not add up to %d cases" % (rows, len(cases)))
    ncol = max(rows)
    nblk = len(rows)
    starts = np.r_[0, np.cumsum(rows)]
    block_h = 3 * row_h + h0 + 0.9
    fig = plt.figure(figsize=(col_w * ncol + 0.8, block_h * nblk))
    subs = np.atleast_1d(fig.subfigures(nblk, 1, hspace=0.02))
    for b, sub in enumerate(subs):
        group = cases[starts[b]:starts[b + 1]]
        if len(group) < ncol:                                       # centre a short row, same panel width
            side = 0.5 * (ncol - len(group))
            sub = sub.subfigures(1, 3, width_ratios=[side, len(group), side], wspace=0)[1]
        axes = sub.subplots(4, len(group), squeeze=False,
                            gridspec_kw={"height_ratios": [h0 / row_h, 1, 1, 1], "hspace": 0.12,
                                         "wspace": 0.35 if ncol > 4 else 0.2})
        for j in range(len(group)):
            for i in (2, 3):
                axes[i, j].sharex(axes[1, j])
            for i in (1, 2):
                axes[i, j].tick_params(labelbottom=False)
            plot_case(axes[:, j], F, group[j], root, C, key, narrow=ncol > 4)
            for ax in axes[1:, j]:
                ax.grid(grid)
        for i, (_, label) in enumerate(QUANTITIES):
            axes[i + 1, 0].set_ylabel(label)
        sub.subplots_adjust(top=0.92 if b == 0 else 0.95, bottom=0.08)
        sub.align_ylabels(axes[1:, 0])
    legend(fig, C)
    return fig


def case_error(F, case):
    """GP error of one case: the mean over Cp, Cf, Ch of the median station error, % of the case's peak |DSMC|
    (predicted stations only, as in scripts/gp_fluxes.py)."""
    m = (F["case"] == case) & F["predicted"]
    return np.mean([np.median(100 * np.abs(F[q + "_gp"][m] - F[q + "_dsmc"][m]) / np.max(np.abs(F[q + "_dsmc"][m])))
                    for q, _ in QUANTITIES])


def best_cases(F):
    """One held-out case per family: the one with the lowest GP error (case_error)."""
    out = []
    for fam in sorted(set(F["family"])):
        cs = sorted({str(c) for c, f in zip(F["case"], F["family"]) if f == fam})
        err = {c: case_error(F, c) for c in cs}
        best = min(err, key=err.get)
        print("  %-14s best %-26s %.2f %%  (median of %d cases %.2f %%)"
              % (fam, best, err[best], len(cs), np.median(list(err.values()))))
        out.append(best)
    return out


def default_cases(F):
    """One held-out case per family: the one with the median Kn of that family's held-out cases."""
    out = []
    for fam in sorted(set(F["family"])):
        cs = sorted({(float(k), str(c)) for c, k, f in zip(F["case"], F["kn"], F["family"]) if f == fam})
        out.append(cs[len(cs) // 2][1])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=os.path.expandvars("$SCRATCH/air_campaign_v2"))
    ap.add_argument("--tag", default="final_smooth4", help="gp/<tag> written by gp_train.py and gp_fluxes.py")
    ap.add_argument("--cases", nargs="+", help="held-out cases to show (default: one per family)")
    ap.add_argument("--per-case", action="store_true", help="one figure per held-out case, in fluxes/cases/")
    ap.add_argument("--abscissa", choices=sorted(ABSCISSA), default="arc",
                    help="arc: arc-length angle (continuous on any wall); centroid: angle about the centroid")
    ap.add_argument("--no-grid", action="store_true", help="turn the style's grid off")
    ap.add_argument("--ncol", type=int, default=4, help="cases per row (e.g. 8 for a landscape layout)")
    ap.add_argument("--rows", type=int, nargs="+", help="cases per row, e.g. 3 4 (overrides --ncol)")
    ap.add_argument("--exclude-families", nargs="+", default=[], help="families to leave out, e.g. diamond_sharp")
    ap.add_argument("--pick", choices=["median-kn", "best"], default="median-kn",
                    help="default case per family: median Kn, or the lowest GP error (case_error)")
    ap.add_argument("--out", help="output stem (default docs/figures/gp_surface_fluxes_<tag>)")
    a = ap.parse_args()
    F = np.load(os.path.join(a.root, "gp", a.tag, "fluxes", "fluxes.npz"))
    keep = ~np.isin(F["family"], a.exclude_families)
    F = {k: F[k][keep] for k in F.files}
    use_style()
    C = colours()
    if a.per_case:
        outdir = os.path.join(a.root, "gp", a.tag, "fluxes", "cases")
        for case in sorted(set(F["case"])):
            fig = figure(F, [str(case)], a.root, C, ABSCISSA[a.abscissa], grid=not a.no_grid, ncol_max=a.ncol)
            save(fig, os.path.join(outdir, str(case)), dpi=150)
            plt.close(fig)
        print("wrote %d per-case figures to %s" % (len(set(F["case"])), outdir))
        return
    cases = a.cases or (best_cases(F) if a.pick == "best" else default_cases(F))
    fig = figure(F, cases, a.root, C, ABSCISSA[a.abscissa], grid=not a.no_grid, ncol_max=a.ncol, rows=a.rows)
    paths = save(fig, a.out or os.path.join(REPO, "docs", "figures", "gp_surface_fluxes_" + a.tag))
    print("wrote %s (%s)" % (", ".join(paths), ", ".join(cases)))


if __name__ == "__main__":
    main()
