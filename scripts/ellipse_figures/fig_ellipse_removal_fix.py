"""Shock-driven ellipse, Kn = 1: cut-cell particle removal in fix AERO_S, old against fixed, at three coupling steps.

Old removal ("remove all", the MoveSurf copy): every particle in every cut cell is deleted at each surface move.
Fixed ("remove inside", 2026-12-16): only particles enclosed by the moved surface are deleted.
Runs (body frame, box offset, nonlinear AERO-S; identical except coupling step and removal):
  old:   KN_1.0_NL_BF_OFF (1e-5 s), KN_1.0_NL_BF_OFF_C50 (5e-6 s), KN_1.0_NL_BF_OFF_C10 (1e-6 s)   faded
  fixed: KN_1.0_RI_C100, KN_1.0_RI_C50, KN_1.0_RI_C10                                            solid
Colour = coupling step. Chen et al. 2012 dashed black (no lift data in the paper).
Panels: F_x(t), F_y(t) (0.1 ms running mean), rotation theta(t), centre trajectory y_c(x_c). Linear scales.
Writes ~/DSMC-GPR/docs/figures/ellipse/ellipse_removal_fix.{svg,png}.

    source ~/DSMC-GPR/rarefied-surrogate/env.sh
    python3 ~/DSMC-GPR/scripts/ellipse_figures/fig_ellipse_removal_fix.py
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ellipse_kin as K  # noqa: E402
from rarefied.plotting import save, use_style  # noqa: E402

OUT = os.path.expanduser('~/DSMC-GPR/docs/figures/ellipse')
STEPS = [('1e-5', r'$1\times10^{-5}$ s', '1_bfoff', '1_ri100'),
         ('5e-6', r'$5\times10^{-6}$ s', '1_c50', '1_ri50'),
         ('1e-6', r'$1\times10^{-6}$ s', '1_c10', '1_ri10')]
FADE = dict(alpha=0.45, lw=0.7)


def smooth(t, y, width=1e-4):
    w = max(int(round(width / (t[1] - t[0]))), 1)
    return np.convolve(y, np.ones(w) / w, mode='valid'), t[w // 2:w // 2 + len(y) - w + 1]


def main():
    use_style()
    cyc = plt.rcParams['axes.prop_cycle'].by_key()['color']
    fig, ax = plt.subplots(2, 2, figsize=(6.6, 4.8), constrained_layout=True)
    (af, al), (at, ay) = ax
    for (_, lab, old, new), c in zip(STEPS, cyc):
        for tag, st in ((old, FADE), (new, {})):
            f = np.loadtxt(os.path.join(K.D, 'dsmcfem_kn%s.csv' % tag), delimiter=',')
            r = K.ours(tag)
            fx, ts = smooth(f[:, 0], f[:, 1])
            fy, _ = smooth(f[:, 0], f[:, 2])
            af.plot(ts * 1e3, fx, color=c, **st)
            al.plot(ts * 1e3, fy, color=c, **st)
            at.plot(r['t'] * 1e3, np.degrees(r['th']), color=c, **st)
            ay.plot(r['x'] * 1e3, r['y'] * 1e3, color=c, **st)
        af.plot([], [], color=c, label='coupling step ' + lab)
    p = K.paper('1')
    pf = np.loadtxt(os.path.join(K.D, 'chen2012_force_kn1.csv'), delimiter=',')
    pt = np.loadtxt(os.path.join(K.D, 'chen2012_traj_kn1.csv'), delimiter=',')
    k = pf[:, 0] > 1e-4
    af.plot(pf[k, 0] * 1e3, pf[k, 1], color='k', ls='--')
    at.plot(p['t'] * 1e3, np.degrees(p['th']), color='k', ls='--')
    ay.plot(pt[:, 0] * 1e3, pt[:, 1] * 1e3, color='k', ls='--')
    af.plot([], [], color='0.4', **FADE, label='old removal (all cut-cell particles)')
    af.plot([], [], color='0.4', label='fixed removal (enclosed particles only)')
    af.plot([], [], color='k', ls='--', label='Chen et al. 2012 (UGKS)')
    for a in (af, al, at):
        a.set_xlim(0, 4)
        a.set_xlabel("Time\n" r"$t$ [ms]")
    af.set_ylabel("Streamwise force\n" r"$F_x$ [N/m]")
    al.set_ylabel("Lift\n" r"$F_y$ [N/m]")
    at.set_ylabel("Rotation\n" r"$\theta$ [deg]")
    ay.set_xlabel("Centre position\n" r"$x_c$ [mm]")
    ay.set_ylabel("Centre position\n" r"$y_c$ [mm]")
    ay.set_xlim(0, None)
    fig.legend(*af.get_legend_handles_labels(), loc='outside upper center', ncol=2, frameon=False,
               title=r'$\mathrm{Kn}=1$, body frame')
    for q in save(fig, os.path.join(OUT, 'ellipse_removal_fix')):
        print(q)


if __name__ == '__main__':
    main()
