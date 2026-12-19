"""Shock-driven ellipse, Kn = 0.1: effect of the SPARTA-AERO-S coupling step, against Chen et al. 2012 (UGKS).

Runs (nonlinear AERO-S, translating body frame, identical except for the coupling step):
  KN_0.1_NL_BF        coupling every 500 DSMC steps = 1e-5 s (production, 0-13 ms; shown to 7 ms)
  KN_0.1_NL_BF_HALFDT coupling every 250 DSMC steps = 5e-6 s (0-7 ms)
  KN_0.1_NL_BF_VSS    1e-5 s, true VSS argon (d 4.11e-10 m, alpha 1.40; the others use alpha 1.0 = VHS), dotted
Panels: streamwise force F_x(t); torque M_z(t) (applied nodal loads about the current centre, 0.1 ms running mean);
rotation theta(t) from the rigid fit (grey line: broadside); centre trajectory y_c(x_c).
Chen et al. (dashed black): Figs. 13, 14, 12 digitized; theta from the double integral of their torque.
Linear scales. Writes ~/DSMC-GPR/docs/figures/ellipse/ellipse_coupling_step.{svg,png}.

    source ~/DSMC-GPR/rarefied-surrogate/env.sh
    python3 ~/DSMC-GPR/scripts/ellipse_figures/fig_ellipse_coupling_step.py
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ellipse_kin as K  # noqa: E402
from rarefied.plotting import save, use_style  # noqa: E402

OUT = os.path.expanduser('~/DSMC-GPR/docs/figures/ellipse')
TMAX = 7.0e-3
RUNS = [('0.1_bf', r'DSMC-FEM, coupling step $1\times10^{-5}$ s'),
        ('0.1_half', r'DSMC-FEM, coupling step $5\times10^{-6}$ s'),
        ('0.1_vss', r'DSMC-FEM, $1\times10^{-5}$ s, true VSS ($\alpha=1.4$)')]
STYLE = {'0.1_vss': dict(ls=(0, (1, 1.5)), lw=1.6)}   # dotted: lies on the 1e-5 s curve


def torque(tag):
    ld = np.loadtxt(os.path.join(K.D, 'dsmcfem_kn%s_loads.csv' % tag), delimiter=',')
    w = int(round(1e-4 / (ld[2, 0] - ld[1, 0]))) + 1
    mz = np.convolve(ld[:, 3], np.ones(w) / w, mode='valid')
    return ld[w // 2:w // 2 + len(mz), 0], mz


def main():
    use_style()
    cyc = plt.rcParams['axes.prop_cycle'].by_key()['color']
    fig, ax = plt.subplots(2, 2, figsize=(6.6, 4.8), constrained_layout=True)
    (af, am), (at, ay) = ax
    p = K.paper('0.1')
    pf = np.loadtxt(os.path.join(K.D, 'chen2012_force_kn0.1.csv'), delimiter=',')
    pt = np.loadtxt(os.path.join(K.D, 'chen2012_traj_kn0.1.csv'), delimiter=',')
    for (tag, lab), c in zip(RUNS, (cyc[1], cyc[2], cyc[3])):
        if not os.path.exists(os.path.join(K.D, 'dsmcfem_kn%s.csv' % tag)):
            continue
        st = STYLE.get(tag, {})
        f = np.loadtxt(os.path.join(K.D, 'dsmcfem_kn%s.csv' % tag), delimiter=',')
        r = K.ours(tag)
        m = f[:, 0] <= TMAX
        af.plot(f[m, 0] * 1e3, f[m, 1], color=c, label=lab, **st)
        tm, mz = torque(tag)
        k = tm <= TMAX
        am.plot(tm[k] * 1e3, mz[k] * 1e3, color=c, **st)
        k = r['t'] <= TMAX
        at.plot(r['t'][k] * 1e3, np.degrees(r['th'][k]), color=c, **st)
        ay.plot(r['x'][k], r['y'][k] * 1e3, color=c, **st)
        ay.plot(r['x'][k][-1], r['y'][k][-1] * 1e3, 'o', ms=3, color=c)
    k = pf[:, 0] <= TMAX
    af.plot(pf[k, 0] * 1e3, pf[k, 1], color='k', ls='--', label='Chen et al. 2012 (UGKS)')
    k = p['tm'] <= TMAX
    am.plot(p['tm'][k] * 1e3, p['mz'][k] * 1e3, color='k', ls='--')
    k = p['t'] <= TMAX
    at.plot(p['t'][k] * 1e3, np.degrees(p['th'][k]), color='k', ls='--')
    xe = K.ours('0.1_bf')
    xmax = np.interp(TMAX, xe['t'], xe['x'])
    k = pt[:, 0] <= xmax
    ay.plot(pt[k, 0], pt[k, 1] * 1e3, color='k', ls='--')
    am.axhline(0, color='0.6', lw=0.6)
    at.axhline(45, color='0.6', lw=0.6)
    for a in (af, am, at):
        a.set_xlim(0, TMAX * 1e3)
        a.set_xlabel("Time\n" r"$t$ [ms]")
    af.set_ylabel("Streamwise force\n" r"$F_x$ [N/m]")
    am.set_ylabel("Torque\n" r"$M_z$ [mN\,m/m]")
    at.set_ylabel("Rotation\n" r"$\theta$ [deg]")
    ay.set_xlim(0, None)
    ay.set_xlabel("Centre position\n" r"$x_c$ [m]")
    ay.set_ylabel("Centre position\n" r"$y_c$ [mm]")
    fig.legend(*af.get_legend_handles_labels(), loc='outside upper center', ncol=2, frameon=False,
               title=r'$\mathrm{Kn}=0.1$')
    for q in save(fig, os.path.join(OUT, 'ellipse_coupling_step')):
        print(q)


if __name__ == '__main__':
    main()
