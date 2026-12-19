"""Shock-driven ellipse, Kn = 0.1: original cut-cell particle removal against the Stage 2 fix, against Chen et al. 2012.

Old removal (the MoveSurf copy): every particle in every cut cell is deleted at each surface move.
Stage 2 ("remove collide", 2026-12-16): only particles enclosed by the moved surface are touched, and those get the
wall collision they missed (impulse tallied into the loads sent to AERO-S).
Runs (body frame, nonlinear AERO-S, 0-13 ms):
  old:     KN_0.1_NL_BF (coupling step 1e-5 s)                                       faded
  Stage 2: KN_0.1_RC_C500 / C250 / C50 (coupling step 1e-5 / 5e-6 / 1e-6 s)          solid, drawn if present
Colour = coupling step. Chen et al. 2012 dashed black (no lift data in the paper).
Panels: F_x(t), F_y(t) (0.1 ms running mean), rotation theta(t) (grey line: broadside), trajectory y_c(x_c).
Linear scales. Writes ~/DSMC-GPR/docs/figures/ellipse/ellipse_kn01_removal_fix.{svg,png}.

    source ~/DSMC-GPR/rarefied-surrogate/env.sh
    python3 ~/DSMC-GPR/scripts/ellipse_figures/fig_ellipse_kn01_removal_fix.py
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ellipse_kin as K  # noqa: E402
from rarefied.plotting import save, use_style  # noqa: E402

OUT = os.path.expanduser('~/DSMC-GPR/docs/figures/ellipse')
OLD = '0.1_bf'
NEW = [('0.1_rc500', r'$1\times10^{-5}$ s'),
       ('0.1_rc250', r'$5\times10^{-6}$ s'),
       ('0.1_rc50', r'$1\times10^{-6}$ s')]
FADE = dict(alpha=0.45, lw=0.7)


def smooth(t, y, width=1e-4):
    w = max(int(round(width / (t[1] - t[0]))), 1)
    return np.convolve(y, np.ones(w) / w, mode='valid'), t[w // 2:w // 2 + len(y) - w + 1]


def draw(axs, tag, c, st):
    af, al, at, ay = axs
    f = np.loadtxt(os.path.join(K.D, 'dsmcfem_kn%s.csv' % tag), delimiter=',')
    r = K.ours(tag)
    fx, ts = smooth(f[:, 0], f[:, 1])
    fy, _ = smooth(f[:, 0], f[:, 2])
    af.plot(ts * 1e3, fx, color=c, **st)
    al.plot(ts * 1e3, fy, color=c, **st)
    at.plot(r['t'] * 1e3, np.degrees(r['th']), color=c, **st)
    ay.plot(r['x'], r['y'] * 1e3, color=c, **st)


def main():
    use_style()
    cyc = plt.rcParams['axes.prop_cycle'].by_key()['color']
    fig, ax = plt.subplots(2, 2, figsize=(6.6, 4.8), constrained_layout=True)
    (af, al), (at, ay) = ax
    axs = (af, al, at, ay)
    draw(axs, OLD, cyc[0], FADE)
    for (tag, lab), c in zip(NEW, cyc):
        if not os.path.exists(os.path.join(K.D, 'dsmcfem_kn%s.csv' % tag)):
            continue
        draw(axs, tag, c, {})
        af.plot([], [], color=c, label='coupling step ' + lab)
    p = K.paper('0.1')
    pf = np.loadtxt(os.path.join(K.D, 'chen2012_force_kn0.1.csv'), delimiter=',')
    pt = np.loadtxt(os.path.join(K.D, 'chen2012_traj_kn0.1.csv'), delimiter=',')
    k = pf[:, 0] > 1e-4
    af.plot(pf[k, 0] * 1e3, pf[k, 1], color='k', ls='--')
    at.plot(p['t'] * 1e3, np.degrees(p['th']), color='k', ls='--')
    ay.plot(pt[:, 0], pt[:, 1] * 1e3, color='k', ls='--')
    at.axhline(90, color='0.6', lw=0.6)
    al.axhline(0, color='0.6', lw=0.6)
    af.plot([], [], color=cyc[0], **FADE, label=r'old removal, $1\times10^{-5}$ s')
    af.plot([], [], color='0.4', label='Stage 2 removal (swept particles collide)')
    af.plot([], [], color='k', ls='--', label='Chen et al. 2012 (UGKS)')
    for a in (af, al, at):
        a.set_xlim(0, 13)
        a.set_xlabel("Time\n" r"$t$ [ms]")
    af.set_ylabel("Streamwise force\n" r"$F_x$ [N/m]")
    al.set_ylabel("Lift\n" r"$F_y$ [N/m]")
    at.set_ylabel("Rotation\n" r"$\theta$ [deg]")
    ay.set_xlabel("Centre position\n" r"$x_c$ [m]")
    ay.set_ylabel("Centre position\n" r"$y_c$ [mm]")
    ay.set_xlim(0, None)
    fig.legend(*af.get_legend_handles_labels(), loc='outside upper center', ncol=2, frameon=False,
               title=r'$\mathrm{Kn}=0.1$, body frame')
    for q in save(fig, os.path.join(OUT, 'ellipse_kn01_removal_fix')):
        print(q)


if __name__ == '__main__':
    main()
