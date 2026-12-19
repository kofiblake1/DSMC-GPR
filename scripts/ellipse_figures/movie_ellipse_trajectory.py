"""Movie of the shock-driven ellipse motion: DSMC-FEM (summer 2026 runs) against Chen et al. 2012, Kn = 1 and 0.1.

Two panels (Kn = 1 left, Kn = 0.1 right), lab frame, equal aspect, flow left to right. Each frame shows:
  DSMC-FEM: filled ellipse at the rigid-fit centre and rotation of AERO-S gdisplac, plus its centre trail.
    Kn = 1 is KN_1.0_RC_C10, Kn = 0.1 KN_0.1_RC_C50 (Stage 2 cut-cell removal, coupling step 1e-6 s, 2026-12-18);
  Chen et al.: dashed outline, reconstructed from the paper (ellipse_kin.paper: x(t) from their F_x, y from their
    trace, theta(t) from their torque), plus its centre trail.
A run that has ended stays frozen at its last state. The Kn = 0.1 panel is a 165 mm window that follows the midpoint of
the two centres (both bodies travel ~1 m). Times 0 to the end of the Kn = 0.1 DSMC-FEM data (13 ms max),
0.025 ms per frame, 20 fps.
Writes ~/DSMC-GPR/docs/figures/ellipse/movies/ellipse_trajectory.mp4 and a still of the last frame
(ellipse_trajectory_final.{svg,png}) and of t = 3.2 ms (ellipse_trajectory_t3p2ms.{svg,png}), through save().

    srun -p dev -c 2 --mem=8G -t 00:30:00 bash -c 'source ~/DSMC-GPR/rarefied-surrogate/env.sh; \
        python3 ~/DSMC-GPR/scripts/ellipse_figures/movie_ellipse_trajectory.py'
"""
import os
import subprocess
import sys
import tempfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ellipse_kin as K  # noqa: E402
from rarefied.plotting import save, use_style  # noqa: E402

OUT = os.path.expanduser('~/DSMC-GPR/docs/figures/ellipse')
KNS = ['1', '0.1']
WIN = {'1': ((-15, 30), (-14, 12)), '0.1': ((-60, 105), (-42, 14))}   # mm; Kn = 0.1 x is relative to the follow point
RUNS = {'1': '1_rc10', '0.1': '0.1_rc50'}   # Stage 2 removal, coupling step 1e-6 s
FPS = 20


def state(d, t):
    tt = min(t, d['t'][-1])
    return np.interp(tt, d['t'], d['x']), np.interp(tt, d['t'], d['y']), np.interp(tt, d['t'], d['th']), tt


def draw(fig, ax, data, col, t):
    for a, k in zip(ax, KNS):
        a.clear()
        o, p = data[k]
        (xl, yl) = WIN[k]
        if k == '0.1':   # follow the midpoint of the two centres
            xm = 0.5e3 * (state(o, t)[0] + state(p, t)[0])
            xl = (xl[0] + max(xm, 0), xl[1] + max(xm, 0))
            a.axvline(0, color='0.85', lw=0.6, zorder=0)
        a.set_xlim(*xl)
        a.set_ylim(*yl)
        a.set_aspect('equal')
        a.set_title(r'$\mathrm{Kn}=%s$' % k)
        a.set_xlabel("Position\n" r"$x$ [mm]")
        a.annotate('', xy=(xl[0] + 0.16 * (xl[1] - xl[0]), yl[1] - 0.08 * (yl[1] - yl[0])),
                   xytext=(xl[0] + 0.04 * (xl[1] - xl[0]), yl[1] - 0.08 * (yl[1] - yl[0])),
                   arrowprops=dict(arrowstyle='->', color='0.4', lw=0.8))
        for d, filled in ((o, True), (p, False)):
            x, y, th, tt = state(d, t)
            m = d['t'] <= tt
            a.plot(d['x'][m] * 1e3, d['y'][m] * 1e3, color=col[k], ls='-' if filled else '--', lw=0.6)
            ex, ey = K.outline(x, y, th)
            if filled:
                a.fill(ex * 1e3, ey * 1e3, color=col[k], alpha=0.35, lw=0)
                a.plot(ex * 1e3, ey * 1e3, color=col[k], lw=0.9)
            else:
                a.plot(ex * 1e3, ey * 1e3, color='k', ls='--', lw=0.9)
            a.plot(x * 1e3, y * 1e3, '+', color='k' if not filled else col[k], ms=4)
        notes = []
        if t > o['t'][-1] + 1e-9:
            notes.append('DSMC-FEM run ends at %.2f ms' % (o['t'][-1] * 1e3))
        if t > p['t'][-1] + 1e-9:
            notes.append('Chen et al. data end at %.2f ms' % (p['t'][-1] * 1e3))
        if notes:
            a.text(0.97, 0.04, '\n'.join(notes), transform=a.transAxes, ha='right', va='bottom', fontsize=7,
                   color='0.3')
    ax[0].set_ylabel("Position\n" r"$y$ [mm]")
    fig.suptitle(r'$t = %.3f$ ms' % (t * 1e3))


def main():
    use_style()
    plt.rcParams['savefig.bbox'] = 'standard'   # movie frames must keep a fixed pixel size
    cyc = plt.rcParams['axes.prop_cycle'].by_key()['color']
    col = {'1': cyc[0], '0.1': cyc[1]}
    data = {k: (K.ours(RUNS[k]), K.paper(k)) for k in KNS}
    TIMES = np.arange(0, min(data['0.1'][0]['t'][-1], 13e-3) + 1e-9, 2.5e-5)
    fig, ax = plt.subplots(1, 2, figsize=(9.0, 3.3), gridspec_kw=dict(width_ratios=[45 / 26, 165 / 56]))
    h = [plt.Rectangle((0, 0), 1, 1, color='0.6', alpha=0.5), plt.Line2D([], [], color='k', ls='--')]
    tmp = os.environ.get('L_SCRATCH_JOB') or tempfile.mkdtemp()
    fdir = os.path.join(tmp, 'ellipse_frames')
    os.makedirs(fdir, exist_ok=True)
    for i, t in enumerate(TIMES):
        draw(fig, ax, data, col, t)
        fig.legend(h, ['DSMC-FEM (Stage 2 particle removal, coupling step 1e-6 s)', 'Chen et al. 2012, reconstructed'],
                   loc='lower center', ncol=2, frameon=False)
        fig.subplots_adjust(left=0.08, right=0.98, bottom=0.24, top=0.86, wspace=0.25)
        fig.savefig(os.path.join(fdir, 'frame_%04d.png' % i), dpi=200)
        if abs(t - 3.2e-3) < 1e-9:
            for q in save(fig, os.path.join(OUT, 'movies', 'ellipse_trajectory_t3p2ms')):
                print(q)
        for lg in fig.legends:
            lg.remove()
    fig.legend(h, ['DSMC-FEM (Stage 2 particle removal, coupling step 1e-6 s)', 'Chen et al. 2012, reconstructed'],
               loc='lower center', ncol=2, frameon=False)
    for q in save(fig, os.path.join(OUT, 'movies', 'ellipse_trajectory_final')):
        print(q)
    mp4 = os.path.join(OUT, 'movies', 'ellipse_trajectory.mp4')
    cmd = (f"ml purge >/dev/null 2>&1; ml system >/dev/null 2>&1; ml ffmpeg/5.0 >/dev/null 2>&1; "
           f"ffmpeg -y -loglevel error -framerate {FPS} -i {fdir}/frame_%04d.png "
           f"-vf 'pad=ceil(iw/2)*2:ceil(ih/2)*2' -c:v libx264 -pix_fmt yuv420p -crf 18 {mp4}")
    subprocess.run(['bash', '-lc', cmd], check=True)
    print(mp4, '%d frames' % len(TIMES))


if __name__ == '__main__':
    main()
