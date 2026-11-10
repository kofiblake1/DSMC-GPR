#!/usr/bin/env python3
"""Pairplot (scatter matrix) of the campaign's sampled conditions, coloured by run status.

    python3 scripts/plot_campaign_pairplot.py \
        --manifest config/campaigns/air_m5-10_80-120km_kn0.05-5_tw500-2500/manifest.csv \
        --ledger $SCRATCH/air_campaign_v2/ledger.json --out campaign_pairplot.svg [--params mach altitude_km T_wall_K]

Default parameters: freestream Mach number, freestream temperature, freestream density (log axis) and wall
temperature; any other numeric manifest column (e.g. altitude_km) can be added with --params (log axes for kn, rho_inf, n_inf,
Re_L, L_m, mfp_inf_m). The output format follows --out's extension (.svg, .png, .pdf). Cases in <manifest dir>/excluded_cases.txt are left out. With --ledger, points are
coloured by status (passed / failed gates / not run yet; colour plus marker shape, so status is not colour
alone); without it, every case is one colour. Off-diagonal panels: case scatter; diagonal: per-status step
histograms of that parameter (counts, unlabelled; the left axis keeps the row's scale).
"""

import argparse
import csv
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LABELS = {"mach": "Mach number", "T_inf_K": "freestream T [K]", "rho_inf": "freestream density [kg/m³]",
          "T_wall_K": "wall T [K]", "kn": "Kn", "altitude_km": "altitude [km]", "U_inf": "U∞ [m/s]",
          "n_inf": "n∞ [1/m³]", "Re_L": "Re_L", "L_m": "body length [m]", "mfp_inf_m": "λ∞ [m]"}
LOG = {"kn", "rho_inf", "n_inf", "Re_L", "L_m", "mfp_inf_m"}

# reference palette (dataviz skill, light mode): categorical slots 1-3, validated all-pairs; text/grid tokens
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3de"
STATUS = [("pass", "passed gates", "#2a78d6", "o"),
          ("fail", "failed gates", "#eb6834", "^"),
          ("pending", "not run yet", "#1baf7a", "s")]


def load(manifest, ledger):
    ex_path = os.path.join(os.path.dirname(os.path.abspath(manifest)), "excluded_cases.txt")
    excluded = ({l.split()[0] for l in open(ex_path) if l.strip() and not l.startswith("#")}
                if os.path.exists(ex_path) else set())
    rows = [r for r in csv.DictReader(open(manifest)) if r["case"] not in excluded]
    led = json.load(open(ledger)) if ledger else None
    for r in rows:
        s = (led or {}).get(r["case"], {}).get("status", "pending")
        r["_status"] = s if s in ("pass", "fail") else "pending"
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--ledger", default=None, help="campaign ledger.json (colours points by status)")
    ap.add_argument("--params", nargs="+", default=["mach", "T_inf_K", "rho_inf", "T_wall_K"])
    ap.add_argument("--out", default="campaign_pairplot.png")
    a = ap.parse_args()

    rows = load(a.manifest, a.ledger)
    P = a.params
    X = {p: np.array([float(r[p]) for r in rows]) for p in P}
    st = np.array([r["_status"] for r in rows])
    groups = [g for g in STATUS if (st == g[0]).any()] if a.ledger else [("all", "cases", STATUS[0][2], "o")]
    sel = {g[0]: (st == g[0]) if a.ledger else np.ones(len(rows), bool) for g in groups}

    n = len(P)
    plt.rcParams["svg.fonttype"] = "none"                 # .svg output: text stays editable text
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK_2,
                         "xtick.color": INK_2, "ytick.color": INK_2, "text.color": INK})
    fig, ax = plt.subplots(n, n, figsize=(2.4 * n + 0.6, 2.4 * n + 0.6), facecolor=SURFACE, squeeze=False)
    for i, py in enumerate(P):
        for j, px in enumerate(P):
            A = ax[i, j]
            A.set_facecolor(SURFACE)
            A.grid(True, color=GRID, lw=0.6)
            A.set_axisbelow(True)
            for s in A.spines.values():
                s.set_color(GRID)
            if px in LOG:
                A.set_xscale("log")
            if py in LOG:
                A.set_yscale("log")
            if i == j:                                     # diagonal: step histogram per status, on a hidden
                x = X[px]                                  # twin axis so the left axis keeps the row's scale
                bins = (np.geomspace(x.min(), x.max(), 16) if px in LOG else np.linspace(x.min(), x.max(), 16))
                H = A.twinx()
                for key, _, col, _ in groups:
                    if sel[key].any():
                        H.hist(x[sel[key]], bins=bins, histtype="step", lw=2, color=col)
                H.set_yticks([])
                for s in H.spines.values():
                    s.set_visible(False)
                pad = (x.max() / x.min()) ** 0.04 if px in LOG else 0.04 * (x.max() - x.min())
                A.set_ylim(*((x.min() / pad, x.max() * pad) if px in LOG else (x.min() - pad, x.max() + pad)))
            else:                                          # off-diagonal: scatter
                for key, _, col, mk in groups:
                    m = sel[key]
                    A.scatter(X[px][m], X[py][m], s=22, marker=mk, c=col, edgecolors=SURFACE, linewidths=0.8,
                              alpha=0.9, zorder=3)
            if i == n - 1:
                A.set_xlabel(LABELS.get(px, px))
            else:
                A.tick_params(labelbottom=False)
            if j == 0:
                A.set_ylabel(LABELS.get(py, py))
            elif j != 0:
                A.tick_params(labelleft=False)
    counts = {g[0]: int(sel[g[0]].sum()) for g in groups}
    handles = [plt.Line2D([], [], ls="", marker=mk, ms=7, mfc=col, mec=SURFACE, label="%s (%d)" % (lab, counts[k]))
               for k, lab, col, mk in groups]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False, bbox_to_anchor=(0.5, 1.0),
               labelcolor=INK)
    fig.suptitle("Campaign conditions: %d cases (%s)" % (len(rows), os.path.basename(os.path.dirname(
        os.path.abspath(a.manifest)))), y=1.035, color=INK, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(a.out, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    print("wrote %s (%d cases; %s)" % (a.out, len(rows), ", ".join("%s %d" % kv for kv in counts.items())))


if __name__ == "__main__":
    main()
