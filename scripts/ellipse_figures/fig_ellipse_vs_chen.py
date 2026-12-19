"""Shock-driven ellipse: SPARTA + AERO-S (summer 2026 runs) against Chen et al. 2012 (UGKS), Kn = 1 and Kn = 0.1.

Plotted: streamwise force F_x (N per 1 m span) against time, and the centre trajectory y_c against x_c, from
ellipse_data.py (DSMC-FEM, solid) and digitize_chen2012.py (Chen et al. Figs. 12-13, dashed). Colour = Kn.
DSMC-FEM: body-frame runs on the Stage 2 cut-cell removal at coupling step 1e-6 s (KN_1.0_RC_C10, KN_0.1_RC_C50), with
the same case on the old removal (KN_1.0_NL, every cut cell emptied at each surface move) faded. Kn = 0.1 is the
nonlinear body-frame run on the old removal (KN_0.1_NL_BF, 2026-12-15), with the summer linear run faded.
Two figures, linear scales except the combined force axis (log, the two Kn differ by ~8x):
  ellipse_vs_chen_combined : both Kn on the same axes, zoomed to the extent of the DSMC-FEM runs
  ellipse_vs_chen_panels   : one column per Kn over the paper's full time / trajectory range
Writes ~/DSMC-GPR/docs/figures/ellipse/<name>.{svg,png}.

    source ~/DSMC-GPR/rarefied-surrogate/env.sh
    python3 ~/DSMC-GPR/scripts/ellipse_figures/fig_ellipse_vs_chen.py
"""
import os

import matplotlib.pyplot as plt
import numpy as np

from rarefied.plotting import save, use_style

D = os.path.expanduser('~/DSMC-GPR/docs/figures/ellipse/data')
OUT = os.path.expanduser('~/DSMC-GPR/docs/figures/ellipse')
KNS = ['1', '0.1']
LAB_T = "Time\n" r"$t$ [ms]"
LAB_F = "Streamwise force\n" r"$F_x$ [N/m]"
LAB_X = "Centre position\n" r"$x_c$ [m]"
LAB_Y = "Centre position\n" r"$y_c$ [mm]"


# DSMC-FEM run shown per Kn (latest), and the earlier run drawn faded.
PRIMARY = {'1': '1_rc10', '0.1': '0.1_rc50'}
FADED = {'1': '1_nl', '0.1': '0.1'}
FADE = dict(alpha=0.45, lw=0.6)


def load():
    ours = {k: np.loadtxt(os.path.join(D, 'dsmcfem_kn%s.csv' % PRIMARY[k]), delimiter=',') for k in KNS}
    ours.update({'faded_' + k: np.loadtxt(os.path.join(D, 'dsmcfem_kn%s.csv' % t), delimiter=',')
                 for k, t in FADED.items()})
    paper = {k: {q: np.loadtxt(os.path.join(D, 'chen2012_%s_kn%s.csv' % (q, k)), delimiter=',')
                 for q in ('force', 'traj')} for k in KNS}
    return ours, paper


def colours():
    cyc = plt.rcParams['axes.prop_cycle'].by_key()['color']
    return {'1': cyc[0], '0.1': cyc[1]}


def draw(axf, axt, k, o, p, c, label_kn, faded=None):
    kn = r'$\mathrm{Kn}=%s$' % k
    if faded is not None:
        axf.plot(faded[:, 0] * 1e3, faded[:, 1], color=c, **FADE)
        axt.plot(faded[:, 3], faded[:, 4] * 1e3, color=c, **FADE)
    axf.plot(o[:, 0] * 1e3, o[:, 1], color=c,
             label=(kn + ', ' if label_kn else '') + 'DSMC-FEM')
    axf.plot(p['force'][:, 0] * 1e3, p['force'][:, 1], color=c, ls='--',
             label=(kn + ', ' if label_kn else '') + 'Chen et al. (UGKS)')
    axt.plot(o[:, 3], o[:, 4] * 1e3, color=c)
    axt.plot(p['traj'][:, 0], p['traj'][:, 1] * 1e3, color=c, ls='--')
    axt.plot(o[-1, 3], o[-1, 4] * 1e3, 'o', ms=3, color=c)  # end of the DSMC-FEM run


def combined(ours, paper, col):
    fig, (axf, axt) = plt.subplots(1, 2, figsize=(6.6, 2.7), constrained_layout=True)
    for k in KNS:
        draw(axf, axt, k, ours[k], paper[k], col[k], True, ours.get('faded_' + k))
    axf.set_yscale('log')
    axf.set_xlim(0, 1.05e3 * ours['0.1'][-1, 0])
    axf.set_xlabel(LAB_T)
    axf.set_ylabel(LAB_F)
    axt.set_xlim(0, 1.05 * ours['0.1'][-1, 3])
    axt.set_xlabel(LAB_X)
    axt.set_ylabel(LAB_Y)
    fig.legend(*axf.get_legend_handles_labels(), loc='outside upper center', ncol=2, frameon=False)
    return fig


def panels(ours, paper, col):
    fig, ax = plt.subplots(2, 2, figsize=(6.6, 4.8), constrained_layout=True)
    for j, k in enumerate(KNS):
        draw(ax[0, j], ax[1, j], k, ours[k], paper[k], col[k], False, ours.get('faded_' + k))
        ax[0, j].set_title(r'$\mathrm{Kn}=%s$' % k)
        ax[0, j].set_xlabel(LAB_T)
        ax[1, j].set_xlabel(LAB_X)
        ax[0, j].set_xlim(0, None)
        ax[1, j].set_xlim(0, None)
    ax[0, 0].set_ylabel(LAB_F)
    ax[1, 0].set_ylabel(LAB_Y)
    h = [plt.Line2D([], [], color='k'), plt.Line2D([], [], color='k', **FADE),
         plt.Line2D([], [], color='k', ls='--'), plt.Line2D([], [], color='k', marker='o', ls='', ms=3)]
    fig.legend(h, ['DSMC-FEM (Stage 2 particle removal, coupling step 1e-6 s)',
                   'earlier DSMC-FEM (Kn = 1: old removal; Kn = 0.1: linear AERO-S)',
                   'Chen et al. 2012 (UGKS)', 'end of DSMC-FEM run'],
               loc='outside upper center', ncol=2, frameon=False)
    return fig


def main():
    use_style()
    ours, paper = load()
    col = colours()
    for name, fig in (('ellipse_vs_chen_combined', combined(ours, paper, col)),
                      ('ellipse_vs_chen_panels', panels(ours, paper, col))):
        for p in save(fig, os.path.join(OUT, name)):
            print(p)
    # numbers quoted in the notes
    for k in KNS:
        o, p = ours[k], paper[k]
        te = min(o[-1, 0], p['force'][-1, 0])
        tt = np.linspace(2e-4, te, 200)
        fo, fp = np.interp(tt, o[:, 0], o[:, 1]), np.interp(tt, p['force'][:, 0], p['force'][:, 1])
        print('Kn=%s  overlap to %.2f ms: mean Fx ours %.3f paper %.3f (%.1f%%), max |diff| %.1f%%' % (
            k, te * 1e3, fo.mean(), fp.mean(), 100 * (fo.mean() / fp.mean() - 1), 100 * np.abs(fo / fp - 1).max()))
        xe = min(o[-1, 3], p['traj'][-1, 0])
        print('        at x_c = %.4f m: y_c ours %.2f mm, paper %.2f mm' % (
            xe, np.interp(xe, o[:, 3], o[:, 4]) * 1e3, np.interp(xe, p['traj'][:, 0], p['traj'][:, 1]) * 1e3))


if __name__ == '__main__':
    main()
