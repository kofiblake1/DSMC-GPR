"""Shock-driven ellipse, Kn = 0.1: convergence of the partitioned SPARTA-AERO-S scheme with the coupling step.

Runs: KN_0.1_RC_C500 / C250 / C50 (Stage 2 cut-cell removal, body frame, coupling step 1e-5 / 5e-6 / 1e-6 s, 0-13 ms).
Panels: first rotation peak, first trough, second peak, and mean streamwise force over 2-4 ms and 4-6 ms, against
the coupling step. Solid markers: DSMC-FEM. Dotted line: first-order (linear in the step) fit through the two
smallest steps, extrapolated to zero. Star at zero step: Chen et al. 2012 (UGKS; theta from the double integral of
their torque). Linear scales.
Writes ~/DSMC-GPR/docs/figures/ellipse/ellipse_convergence.{svg,png}; prints the values, the observed ratio
(change 1e-5 -> 1e-6) / (change 1e-5 -> 5e-6) (1.8 for first order) and the extrapolated values.

    source ~/DSMC-GPR/rarefied-surrogate/env.sh
    python3 ~/DSMC-GPR/scripts/ellipse_figures/fig_ellipse_convergence.py
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import argrelextrema

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ellipse_kin as K  # noqa: E402
from rarefied.plotting import save, use_style  # noqa: E402

OUT = os.path.expanduser('~/DSMC-GPR/docs/figures/ellipse')
RUNS = [('0.1_rc500', 10.0), ('0.1_rc250', 5.0), ('0.1_rc50', 1.0)]   # tag, coupling step [us]


def extrema(t, th):
    out = []
    for f in (np.greater, np.less):
        out += [(t[i], th[i]) for i in argrelextrema(th, f, order=max(5, len(t) // 60))[0] if t[i] < t[-1] - 2e-4]
    return sorted(out)[:3]   # peak 1, trough, peak 2 (with times)


def main():
    use_style()
    cyc = plt.rcParams['axes.prop_cycle'].by_key()['color']
    p = K.paper('0.1')
    pf = np.loadtxt(os.path.join(K.D, 'chen2012_force_kn0.1.csv'), delimiter=',')
    chen = [v for _, v in extrema(p['t'], np.degrees(p['th']))]
    chen_t = [t for t, _ in extrema(p['t'], np.degrees(p['th']))]
    wins = [(2e-3, 4e-3), (4e-3, 6e-3)]
    chen += [pf[(pf[:, 0] > a) & (pf[:, 0] <= b), 1].mean() for a, b in wins]
    dts, vals, tex = [], [], []
    for tag, dt in RUNS:
        r = np.loadtxt(os.path.join(K.D, 'dsmcfem_kn%s_rigid.csv' % tag), delimiter=',')
        f = np.loadtxt(os.path.join(K.D, 'dsmcfem_kn%s.csv' % tag), delimiter=',')
        ex = extrema(r[:, 0], r[:, 3])
        dts.append(dt)
        vals.append([v for _, v in ex] + [f[(f[:, 0] > a) & (f[:, 0] <= b), 1].mean() for a, b in wins])
        tex.append([t for t, _ in ex])
    dts, vals, tex = np.array(dts), np.array(vals), np.array(tex)

    names = ['First rotation peak', 'First trough', 'Second rotation peak', r'Mean $F_x$, 2--4 ms']
    ylab = [r'$\theta_{\max,1}$ [deg]', r'$\theta_{\min,1}$ [deg]', r'$\theta_{\max,2}$ [deg]', r'$\bar F_x$ [N/m]']
    fig, ax = plt.subplots(2, 2, figsize=(6.6, 4.8), constrained_layout=True)
    print('quantity            1e-5      5e-6      1e-6    ratio  extrap   Chen')
    for k, a in enumerate(ax.flat):
        v = vals[:, k]
        ext = v[2] - (v[1] - v[2]) * dts[2] / (dts[1] - dts[2])
        xs = np.array([0, dts[1]])
        a.plot(xs, ext + (v[1] - v[2]) / (dts[1] - dts[2]) * xs, color=cyc[2], ls=':', lw=1.2)
        a.plot(dts, v, 'o-', color=cyc[2], ms=4)
        a.plot([0], [ext], 'o', mfc='white', mec=cyc[2], ms=4)
        a.plot([0], [chen[k]], '*', color='k', ms=8)
        a.set_xlim(-0.5, 10.5)
        a.set_xlabel("Coupling step\n" r"$\Delta t_c$ [$\mu$s]")
        a.set_ylabel(names[k] + '\n' + ylab[k])
    for k in range(len(chen)):
        v = vals[:, k]
        ext = v[2] - (v[1] - v[2]) * dts[2] / (dts[1] - dts[2])
        lab = ['theta peak 1', 'theta trough', 'theta peak 2', 'Fx 2-4 ms', 'Fx 4-6 ms'][k]
        print('%-16s %8.3f  %8.3f  %8.3f   %5.2f  %6.3f  %6.3f' % (lab, *v, (v[2] - v[0]) / (v[1] - v[0]), ext, chen[k]))
    for k, lab in enumerate(['peak 1', 'trough', 'peak 2']):
        t = tex[:, k] * 1e3
        print('time %-8s %8.3f  %8.3f  %8.3f   %5.2f  %6.3f  %6.3f ms' % (
            lab, *t, (t[2] - t[0]) / (t[1] - t[0]), t[2] - (t[1] - t[2]) / 4, chen_t[k] * 1e3))
    h = [plt.Line2D([], [], color=cyc[2], marker='o', ms=4),
         plt.Line2D([], [], color=cyc[2], ls=':'),
         plt.Line2D([], [], color='k', marker='*', ls='none', ms=8)]
    fig.legend(h, ['DSMC-FEM, Stage 2 removal', 'first-order extrapolation to zero step', 'Chen et al. 2012 (UGKS)'],
               loc='outside upper center', ncol=3, frameon=False, title=r'$\mathrm{Kn}=0.1$')
    for q in save(fig, os.path.join(OUT, 'ellipse_convergence')):
        print(q)


if __name__ == '__main__':
    main()
