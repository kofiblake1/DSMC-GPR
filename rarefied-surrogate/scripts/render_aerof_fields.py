#!/usr/bin/env python3
"""Render an AERO-F argon-cylinder solution (z = 0 plane, one output step -- default
the last -- of the viz/ snapshot) for physical inspection, plus its convergence history.

Rows: full domain and near-body view of T, Mach, p, rho (p and rho log);
residual and drag (Lx) histories with the step-1/step-2 boundary; the top/bottom
temperature asymmetry |T(x,y) - T(x,-y)| / T, which exposes boundary-driven
disturbances.

    python3 scripts/render_aerof_fields.py <case_root> <sim> --out <png> [--viz viz] [--title ...] [--step -1]
"""

import argparse
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from rarefied.aerof import stations as CS  # noqa: E402


def history(sim_dir):
    its, res, step = [], [], []
    for s in (1, 2):
        p = os.path.join(sim_dir, "log_step%d.out" % s)
        if not os.path.exists(p):
            continue
        for line in open(p):
            m = re.match(r"It\s+(\d+): Res = ([0-9.eE+-]+)", line)
            if m:
                its.append(int(m.group(1))); res.append(float(m.group(2))); step.append(s)
    return np.array(its), np.array(res), np.array(step)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("sim")
    ap.add_argument("--viz", default="viz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="")
    ap.add_argument("--D", type=float, default=0.3048)
    ap.add_argument("--step", type=int, default=-1, help="xpost output step (python index; -1 = last)")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    from matplotlib.tri import Triangulation

    sim_dir = os.path.join(a.root, "simulations", a.sim)
    pp = os.path.join(sim_dir, a.viz, "postpro")
    ids, xy, tris, wall = CS.read_plane(os.path.join(a.root, "sources", a.sim + ".top"))
    f = {n: CS.read_xpost_last(os.path.join(pp, n + ".xpost"), a.step)[ids] for n in ("Temperature", "Mach", "Pressure", "Density")}
    tri = Triangulation(xy[:, 0], xy[:, 1], tris)
    r = np.hypot(*xy.T)
    Rff = r.max()

    INK, INK2, GRID, BG = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
    seq = LinearSegmentedColormap.from_list("blue_seq", ["#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"])
    plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.edgecolor": GRID})
    fig, ax = plt.subplots(3, 4, figsize=(18, 13), facecolor=BG, constrained_layout=True)
    theta = np.linspace(0, 2 * np.pi, 400)
    fields = [("Temperature", "T [K]", False), ("Mach", "Mach", False), ("Pressure", "p [Pa] (log)", True),
              ("Density", "rho [kg/m^3] (log)", True)]
    D = a.D
    views = [("full domain (R = %.2f m = %.1f D)" % (Rff, Rff / D), (-Rff, Rff, -Rff, Rff)),
             ("near body", (-2.5 * D, 4.0 * D, -3.0 * D, 3.0 * D))]
    for i, (vname, (x0, x1, y0, y1)) in enumerate(views):
        for j, (key, lab, log) in enumerate(fields):
            a_ = ax[i, j]
            a_.set_facecolor(BG)
            v = f[key]
            norm = LogNorm(vmin=max(np.percentile(v, 0.5), 1e-30), vmax=v.max()) if log else None
            pc = a_.tripcolor(tri, v, shading="gouraud", cmap=seq, norm=norm,
                              **({} if log else {"vmin": v.min(), "vmax": v.max()}))
            a_.plot(0.5 * D * np.cos(theta), 0.5 * D * np.sin(theta), color=INK, lw=1.0)
            a_.set_xlim(x0, x1); a_.set_ylim(y0, y1); a_.set_aspect("equal")
            a_.set_title("%s -- %s" % (lab, vname), fontsize=9)
            fig.colorbar(pc, ax=a_, shrink=0.8)
    # convergence
    its, res, step = history(sim_dir)
    a_ = ax[2, 0]
    a_.set_facecolor(BG); a_.grid(True, color=GRID, lw=0.8)
    for s, c in ((1, "#2a78d6"), (2, "#eb6834")):
        m = step == s
        if m.any():
            a_.semilogy(its[m], res[m], color=c, lw=1.2, label="step %d" % s)
    a_.set_xlabel("iteration"); a_.set_ylabel("relative residual"); a_.legend(frameon=False)
    a_.set_title("residual history", fontsize=9)
    a_ = ax[2, 1]
    a_.set_facecolor(BG); a_.grid(True, color=GRID, lw=0.8)
    ld = os.path.join(sim_dir, "results", "LiftandDrag.out")
    if os.path.exists(ld):
        L = np.loadtxt(ld, comments="#", ndmin=2)
        a_.plot(L[:, 0], L[:, 4], color="#2a78d6", lw=1.2)
        if len(L) > 20:
            lo, hi = np.percentile(L[len(L) // 3:, 4], [1, 99])
            pad = 0.25 * (hi - lo + 1e-30)
            a_.set_ylim(lo - pad, hi + pad)
    a_.set_xlabel("iteration"); a_.set_ylabel("drag Lx [N over the span]"); a_.set_title("drag history", fontsize=9)
    # asymmetry
    pf = CS.PlaneField(xy, tris, {"T": f["Temperature"]})
    Tm = pf.interp(np.column_stack((xy[:, 0], -xy[:, 1])), ("T",))["T"]
    asym = np.abs(f["Temperature"] - Tm) / np.maximum(f["Temperature"], Tm)
    asym = np.where(np.isfinite(asym), asym, 0.0)
    for j, (vname, (x0, x1, y0, y1)) in zip((2, 3), views):
        a_ = ax[2, j]
        a_.set_facecolor(BG)
        pc = a_.tripcolor(tri, np.maximum(100 * asym, 1e-3), shading="gouraud", cmap=seq,
                          norm=LogNorm(vmin=1e-2, vmax=max(1.0, 100 * asym.max())))
        a_.plot(0.5 * D * np.cos(theta), 0.5 * D * np.sin(theta), color=INK, lw=1.0)
        a_.set_xlim(x0, x1); a_.set_ylim(y0, y1); a_.set_aspect("equal")
        a_.set_title("top/bottom T asymmetry [%%] -- %s (max %.2f%%)" % (vname.split(" (")[0], 100 * asym.max()),
                     fontsize=9)
        fig.colorbar(pc, ax=a_, shrink=0.8)
    last = "step %d it %d, res %.2e" % (step[-1], its[-1], res[-1]) if len(its) else "no history"
    if a.step != -1:
        last += "; fields at output step %d" % a.step
    fig.suptitle("%s   [%s]" % (a.title or a.sim, last), color=INK)
    fig.savefig(a.out, dpi=110, facecolor=BG)
    print("wrote", a.out, "|", last, "| max asymmetry %.2f%%" % (100 * asym.max()))


if __name__ == "__main__":
    main()
