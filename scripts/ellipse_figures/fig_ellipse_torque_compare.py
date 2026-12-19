"""Shock-driven ellipse, Kn = 0.1: aerodynamic torque compared directly with Chen et al. 2012 (UGKS, Fig. 14).

Chen et al. plot M_z(t) but not theta(t); our theta comparison integrates their torque twice (ellipse_kin.paper).
This figure compares the torque itself, to separate a real damping difference from integration effects.
DSMC-FEM torque: applied nodal SPARTA loads about the current mass centre (dsmcfem_kn<tag>_loads.csv), 0.1 ms running
mean. Runs: KN_0.1_RC_C500 / C250 / C50 (Stage 2 removal, coupling step 1e-5 / 5e-6 / 1e-6 s).
Panels: (a) M_z(t); (b) M_z against rotation theta;
(c) angular impulse per torque half-cycle; (d) self-check: theta from double-integrating our torque against our rigid
fit, and Chen's integrated theta.
Linear scales. Writes ~/DSMC-GPR/docs/figures/ellipse/ellipse_torque_compare.{svg,png} and prints the comparison.

    source ~/DSMC-GPR/rarefied-surrogate/env.sh
    python3 ~/DSMC-GPR/scripts/ellipse_figures/fig_ellipse_torque_compare.py
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ellipse_kin as K  # noqa: E402
from rarefied.plotting import save, use_style  # noqa: E402

OUT = os.path.expanduser('~/DSMC-GPR/docs/figures/ellipse')
RUNS = [('0.1_rc500', r'$1\times10^{-5}$ s'), ('0.1_rc250', r'$5\times10^{-6}$ s'), ('0.1_rc50', r'$1\times10^{-6}$ s')]
BEST = '0.1_rc50'


def torque(tag, width=1e-4):
    ld = np.loadtxt(os.path.join(K.D, 'dsmcfem_kn%s_loads.csv' % tag), delimiter=',')[1:]
    w = int(round(width / (ld[1, 0] - ld[0, 0]))) + 1
    mz = np.convolve(ld[:, 3], np.ones(w) / w, mode='valid')
    return ld[w // 2:w // 2 + len(mz), 0], mz, ld


def dbl(t, a):
    h = np.diff(t)
    v = np.concatenate([[0], np.cumsum(0.5 * (a[1:] + a[:-1]) * h)])
    return v, np.concatenate([[0], np.cumsum(0.5 * (v[1:] + v[:-1]) * h)])


def half_cycles(t, m, tend):
    """Zero crossings of m and the angular impulse between them (first lobe starts at t = 0)."""
    s = np.sign(m)
    i = np.where(s[1:] * s[:-1] < 0)[0]
    tz = t[i] - m[i] * (t[i + 1] - t[i]) / (m[i + 1] - m[i])
    edges = np.concatenate([[0.0], tz[tz < tend]])
    imp = [np.trapz(m[(t >= a) & (t <= b)], t[(t >= a) & (t <= b)]) for a, b in zip(edges[:-1], edges[1:])]
    return edges, np.array(imp)


def main():
    use_style()
    cyc = plt.rcParams['axes.prop_cycle'].by_key()['color']
    p = K.paper('0.1')
    ct, cm = p['tm'], p['mz']
    tg = np.linspace(0, ct[-1], 4000)
    cmg = np.interp(tg, ct, cm)
    _, cth = dbl(tg, cmg / K.I_E)
    fig, ax = plt.subplots(2, 2, figsize=(6.6, 4.8), constrained_layout=True)
    (aa, ab), (ac, ad) = ax
    tend = {}
    for (tag, lab), c in zip(RUNS, cyc):
        if not os.path.exists(os.path.join(K.D, 'dsmcfem_kn%s_loads.csv' % tag)):
            continue
        t, m, _ = torque(tag)
        r = K.ours(tag)
        tend[tag] = t[-1]
        aa.plot(t * 1e3, m * 1e3, color=c, label='DSMC-FEM, coupling step ' + lab)
        ab.plot(np.degrees(np.interp(t, r['t'], r['th'])), m * 1e3, color=c)
    aa.plot(ct * 1e3, cm * 1e3, color='k', ls='--', label='Chen et al. 2012 (UGKS)')
    ab.plot(np.degrees(cth), cmg * 1e3, color='k', ls='--')

    # angular impulse per half-cycle, best run against Chen, over the common time range
    t, m, ld = torque(BEST)
    te = min(t[-1], ct[-1])
    e_o, j_o = half_cycles(t, m, te)
    e_c, j_c = half_cycles(tg, cmg, te)
    n = min(len(j_o), len(j_c))
    x = np.arange(1, n + 1)
    ac.bar(x - 0.18, j_c[:n] * 1e6, 0.36, color='0.55', label='Chen et al. 2012')
    ac.bar(x + 0.18, j_o[:n] * 1e6, 0.36, color=cyc[2], label=r'DSMC-FEM, $1\times10^{-6}$ s')
    ac.axhline(0, color='0.6', lw=0.6)
    ac.set_xticks(x)

    # self-check: double-integrate our own raw torque with our mesh inertia, compare with the rigid fit
    r = K.ours(BEST)
    _, thi = dbl(ld[:, 0], ld[:, 3] / K.I_MESH)
    ad.plot(r['t'] * 1e3, np.degrees(r['th']), color=cyc[2], label=r'DSMC-FEM rigid fit ($1\times10^{-6}$ s)')
    ad.plot(ld[:, 0] * 1e3, np.degrees(thi), color='k', ls=':', lw=1.4, label='DSMC-FEM, double integral of torque')
    ad.plot(tg * 1e3, np.degrees(cth), color='k', ls='--', label='Chen, double integral of torque')

    aa.axhline(0, color='0.6', lw=0.6)
    ab.axhline(0, color='0.6', lw=0.6)
    aa.set_xlim(0, 13)
    ad.set_xlim(0, 13)
    aa.set_xlabel("Time\n" r"$t$ [ms]")
    aa.set_ylabel("Torque\n" r"$M_z$ [mN\,m/m]")
    ab.set_xlabel("Rotation\n" r"$\theta$ [deg]")
    ab.set_ylabel("Torque\n" r"$M_z$ [mN\,m/m]")
    ac.set_xlabel("Torque half-cycle\n" r"$k$")
    ac.set_ylabel("Angular impulse\n" r"$\int M_z\,dt$ [$\mu$N\,m\,s/m]")
    ad.set_xlabel("Time\n" r"$t$ [ms]")
    ad.set_ylabel("Rotation\n" r"$\theta$ [deg]")
    ac.legend(loc='upper left', fontsize='small')
    ad.set_ylim(-5, 150)
    ad.legend(loc='upper center', fontsize='small')
    fig.legend(*aa.get_legend_handles_labels(), loc='outside upper center', ncol=2, frameon=False,
               title=r'$\mathrm{Kn}=0.1$')
    for q in save(fig, os.path.join(OUT, 'ellipse_torque_compare')):
        print(q)

    # ---- printed comparison ----
    print('torque zero crossings [ms]  Chen:', ' '.join('%.3f' % v for v in e_c[1:] * 1e3))
    print('                            ours:', ' '.join('%.3f' % v for v in e_o[1:] * 1e3))
    print('angular impulse per half-cycle [uN m s/m]  (Chen, ours, ratio)')
    for k in range(n):
        print('  %d  %8.3f %8.3f  %.3f' % (k + 1, j_c[k] * 1e6, j_o[k] * 1e6, j_o[k] / j_c[k]))
    for lo, hi in ((0, 2e-3), (2e-3, 4e-3), (4e-3, 6e-3), (6e-3, 8e-3), (8e-3, te)):
        k = (tg > lo) & (tg <= hi)
        mo = np.interp(tg[k], t, m)
        print('  %.0f-%.1f ms: |M| mean Chen %.3f ours %.3f mN m/m, max Chen %+.3f/%+.3f ours %+.3f/%+.3f' % (
            lo * 1e3, hi * 1e3, np.abs(cmg[k]).mean() * 1e3, np.abs(mo).mean() * 1e3,
            cmg[k].min() * 1e3, cmg[k].max() * 1e3, mo.min() * 1e3, mo.max() * 1e3))
    k = tg <= te
    print('  rms(ours - Chen) over 0-%.2f ms: %.3f mN m/m (rms Chen %.3f)' % (
        te * 1e3, np.sqrt(np.mean((np.interp(tg[k], t, m) - cmg[k]) ** 2)) * 1e3, np.sqrt(np.mean(cmg[k] ** 2)) * 1e3))
    thr = np.interp(ld[:, 0], r['t'], r['th'])
    print('  self-check: max |theta_int - theta_rigid| = %.2f deg over 0-%.2f ms' % (
        np.degrees(np.abs(thi - thr).max()), ld[-1, 0] * 1e3))

if __name__ == '__main__':
    main()
