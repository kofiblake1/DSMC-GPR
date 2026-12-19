"""Shock-driven ellipse: publication comparison with Chen et al. 2012 (UGKS), one figure per Knudsen number.

Three panels stacked vertically, in the order of the quantities Chen et al. report:
  (a) streamwise force F_x(t)  (Chen Fig. 13)
  (b) torque M_z(t)            (Chen Fig. 14)
  (c) center trajectory y_c(x_c) (Chen Fig. 12), same unit on both axes (Kn = 1: mm; Kn = 0.1: m)
DSMC-FEM: Stage 2 cut-cell removal, body frame, nonlinear AERO-S, coupling step 1e-6 s
(Kn = 1: KN_1.0_RC_C10; Kn = 0.1: KN_0.1_RC_C50). Force and torque: 0.1 ms running mean of the SPARTA loads
(torque = applied nodal loads about the current mass center). Trajectory: rigid fit of the AERO-S displacements.
DSMC-FEM curves are clipped to the end of Chen's data (Kn = 1: 3.57 ms; Kn = 0.1: 13 ms).
Chen et al.: digitized from the PDF vector paths, dashed black. Linear scales.
Writes ~/DSMC-GPR/docs/figures/ellipse/ellipse_publication_kn1.{svg,png} and ellipse_publication_kn01.{svg,png}.

    source ~/DSMC-GPR/rarefied-surrogate/env.sh
    python3 ~/DSMC-GPR/scripts/ellipse_figures/fig_ellipse_publication.py
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ellipse_kin as K  # noqa: E402
from rarefied.plotting import save, use_style  # noqa: E402

OUT = os.path.expanduser('~/DSMC-GPR/docs/figures/ellipse')
HEADROOM = {'1': 0.5, '0.1': 0.5}   # extra F_x axis height (fraction of range) for the in-panel legend
# Kn, run tag, file suffix, colour index, trajectory unit scale and name (same unit on both axes)
CASES = [('1', '1_rc10', 'kn1', 1, 1e3, 'mm'),
         ('0.1', '0.1_rc50', 'kn01', 1, 1.0, 'm')]


def running_mean(t, y, width=1e-4):
    w = max(int(round(width / (t[1] - t[0]))), 1)
    return t[w // 2:w // 2 + len(y) - w + 1], np.convolve(y, np.ones(w) / w, mode='valid')


def load(name):
    return np.loadtxt(os.path.join(K.D, name), delimiter=',')


def main():
    use_style()
    cyc = plt.rcParams['axes.prop_cycle'].by_key()['color']
    for kn, tag, fname, ci, xs, unit in CASES:
        c = cyc[ci]
        pf, pm, pt = (load('chen2012_%s_kn%s.csv' % (q, kn)) for q in ('force', 'torque', 'traj'))
        tend = min(pf[-1, 0], pm[-1, 0])
        f = load('dsmcfem_kn%s.csv' % tag)
        ld = load('dsmcfem_kn%s_loads.csv' % tag)[1:]
        r = load('dsmcfem_kn%s_rigid.csv' % tag)
        tf, fx = running_mean(f[:, 0], f[:, 1])
        tm, mz = running_mean(ld[:, 0], ld[:, 3])
        k = r[:, 0] <= tend + 1e-9

        fig, (af, am, ay) = plt.subplots(3, 1, figsize=(3.4, 6.6), constrained_layout=True)
        m = tf <= tend
        af.plot(tf[m] * 1e3, fx[m], color=c, label='DSMC-FEM (present)')
        q = pf[:, 0] > 2e-5   # drop the digitized start-up point at t = 0
        af.plot(pf[q, 0] * 1e3, pf[q, 1], color='k', ls='--', label='Chen et al. (2012)')
        m = tm <= tend
        am.plot(tm[m] * 1e3, mz[m] * 1e3, color=c)
        am.plot(pm[:, 0] * 1e3, pm[:, 1] * 1e3, color='k', ls='--')
        am.axhline(0, color='0.6', lw=0.6)
        ay.plot(r[k, 1] * xs, r[k, 2] * xs, color=c)
        ay.plot(pt[:, 0] * xs, pt[:, 1] * xs, color='k', ls='--')

        for a in (af, am):
            a.set_xlim(0, tend * 1e3)
            a.set_xlabel("Time\n" r"$t$ [ms]")
        af.set_ylabel("Streamwise force\n" r"$F_x$ [N/m]")
        am.set_ylabel("Torque\n" r"$M_z$ [mN\,m/m]")
        ay.set_xlabel("Center position\n" r"$x_c$ [%s]" % unit)
        ay.set_ylabel("Center position\n" r"$y_c$ [%s]" % unit)
        ay.set_xlim(0, None)
        for a, lab in zip((af, am, ay), 'abc'):
            a.set_title('(%s)' % lab, loc='left', fontsize='medium')
        lo, hi = af.get_ylim()
        af.set_ylim(lo, hi + HEADROOM[kn] * (hi - lo))   # room for the legend above the curves
        af.legend(loc='upper right', fontsize='x-small')
        fig.suptitle(r'$\mathrm{Kn}=%s$' % kn)
        for p in save(fig, os.path.join(OUT, 'ellipse_publication_%s' % fname)):
            print(p)


if __name__ == '__main__':
    main()
