"""Shock-driven ellipse: torque and rotation, DSMC-FEM (summer 2026) against Chen et al. 2012 (UGKS), Kn = 1 and 0.1.

Solid: KN_1.0_RC_C10 / KN_0.1_RC_C50 (Stage 2 removal, coupling step 1e-6 s, 2026-12-18). Earlier: (Kn = 0.1: body-frame
run KN_0.1_NL_BF, old removal, 2026-12-15). Faded: Kn = 1 the same case on the old removal (KN_1.0_NL); Kn = 0.1
the summer linear run. Torque from the applied nodal SPARTA loads dsmcforx/y about the current mass
centre, 0.1 ms running mean; rotation from the rigid fit. The summer linear runs are faded.
Top row: torque M_z (N m per 1 m span, counter-clockwise +) against time.
  DSMC-FEM, solid: I theta'' from the AERO-S rigid fit (the runs did not write the torque).
  DSMC-FEM + k theta, dotted: the same plus the spurious restoring torque of the LINEAR AERO-S model
    (*NONLINEAR is commented out in ShockEllipse, so moment arms stay at the reference attitude while SPARTA's
    loads act on the rotated body: error = theta * sum(r0 . f) = -k theta). k from free-molecular panel loads
    (free_molecular.py): 2.08e-3 at Kn = 1; 2.08e-2 at Kn = 0.1 is that value scaled by density (rough).
  Chen et al., dashed: Fig. 14, digitized.
Bottom row: rotation theta from the initial attitude (long axis at +45 deg); DSMC-FEM from the rigid fit, Chen et al.
from the double integral of their torque. The grey line marks broadside (theta = 45 deg).
Linear scales. Writes ~/DSMC-GPR/docs/figures/ellipse/ellipse_rotation.{svg,png}.

    source ~/DSMC-GPR/rarefied-surrogate/env.sh
    python3 ~/DSMC-GPR/scripts/ellipse_figures/fig_ellipse_rotation.py
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ellipse_kin as K  # noqa: E402
from rarefied.plotting import save, use_style  # noqa: E402

OUT = os.path.expanduser('~/DSMC-GPR/docs/figures/ellipse')
KNS = ['1', '0.1']
NL = {'1': '1_rc10', '0.1': '0.1_rc50'}   # latest run per Kn (Stage 2 removal, coupling step 1e-6 s)
FADED = {'1': '1_nl', '0.1': '0.1'}   # earlier run, faded


def torque_from_loads(tag):
    """Torque from the applied nodal loads (dsmcfem_kn<tag>_loads.csv), 0.1 ms running mean."""
    ld = np.loadtxt(os.path.join(K.D, 'dsmcfem_kn%s_loads.csv' % tag), delimiter=',')
    w = int(round(1e-4 / (ld[2, 0] - ld[1, 0]))) + 1
    mz = np.convolve(ld[:, 3], np.ones(w) / w, mode='valid')
    return ld[w // 2:w // 2 + len(mz), 0], mz


def main():
    use_style()
    cyc = plt.rcParams['axes.prop_cycle'].by_key()['color']
    col = {'1': cyc[0], '0.1': cyc[1]}
    fig, ax = plt.subplots(2, 2, figsize=(6.6, 4.8), constrained_layout=True)
    FADE = dict(alpha=0.45, lw=0.6)
    for j, k in enumerate(KNS):
        o, p, c = K.ours(FADED[k]), K.paper(k), col[k]
        a = ax[0, j]
        a.axhline(0, color='0.6', lw=0.6)
        # nonlinear run: torque from the applied nodal loads, 0.1 ms running mean; summer linear run faded
        n = K.ours(NL[k])
        tn, mn = torque_from_loads(NL[k])
        a.plot(tn * 1e3, mn * 1e3, color=c)
        if FADED[k] in ('1', '0.1'):   # summer linear runs: I theta'' and the arm-error estimate
            a.plot(o['tm'] * 1e3, o['mz'] * 1e3, color=c, **FADE)
            a.plot(o['tm'] * 1e3, (o['mz'] + K.K_LIN[k] * o['th'][1:-1]) * 1e3, color=c, ls=':', **FADE)
        else:                          # earlier nonlinear run: torque from its applied loads
            tf, mf = torque_from_loads(FADED[k])
            a.plot(tf * 1e3, mf * 1e3, color=c, **FADE)
        ax[1, j].plot(n['t'] * 1e3, np.degrees(n['th']), color=c)
        ax[1, j].plot(o['t'] * 1e3, np.degrees(o['th']), color=c, **FADE)
        a.plot(p['tm'] * 1e3, p['mz'] * 1e3, color=c, ls='--')
        a.set_title(r'$\mathrm{Kn}=%s$' % k)
        a.set_xlabel("Time\n" r"$t$ [ms]")
        a.set_xlim(0, 4.0 if k == '1' else None)
        b = ax[1, j]
        b.axhline(45, color='0.6', lw=0.6)
        b.plot(p['t'] * 1e3, np.degrees(p['th']), color=c, ls='--')
        b.set_xlabel("Time\n" r"$t$ [ms]")
        b.set_xlim(0, 4.0 if k == '1' else None)
        q = n
        print('Kn=%s: theta ours at %.2f ms %.1f deg (max %.1f), paper at its end (%.2f ms) %.1f deg, max %.1f deg' % (
            k, 1e3 * min(q['t'][-1], p['t'][-1]), np.degrees(np.interp(min(q['t'][-1], p['t'][-1]), q['t'], q['th'])),
            np.degrees(q['th'].max()), 1e3 * p['t'][-1], np.degrees(p['th'][-1]), np.degrees(p['th'].max())))
    ax[0, 0].set_ylabel("Torque\n" r"$M_z$ [mN\,m/m]")
    ax[1, 0].set_ylabel("Rotation\n" r"$\theta$ [deg]")
    h = [plt.Line2D([], [], color='k'), plt.Line2D([], [], color='k', **FADE),
         plt.Line2D([], [], color='k', ls=':'), plt.Line2D([], [], color='k', ls='--')]
    fig.legend(h, ['DSMC-FEM (Stage 2 particle removal, coupling step 1e-6 s)',
                   'earlier DSMC-FEM (Kn = 1: old removal; Kn = 0.1: linear AERO-S)',
                   r'linear $+\,k\theta$ (arm-error estimate)', 'Chen et al. 2012 (UGKS)'],
               loc='outside upper center', ncol=2, frameon=False)
    for q in save(fig, os.path.join(OUT, 'ellipse_rotation')):
        print(q)


if __name__ == '__main__':
    main()
