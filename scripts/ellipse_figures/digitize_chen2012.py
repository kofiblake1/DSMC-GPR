"""Digitize Chen, Xu, Lee & Cai, J. Comput. Phys. 231 (2012) 6643, Figs. 12 (centre traces), 13 (x-force), 14 (torque).

The figures in the PDF are vector graphics, so this reads the drawn polylines directly; it does not trace pixels.
Each page is exported to PostScript with poppler's pdftops, the stroked paths are parsed (ps_paths.py), and each
curve is mapped to data units with a linear fit to the panel's major tick marks. The tick values below were read
from the printed tick labels. Writes ~/DSMC-GPR/docs/figures/ellipse/data/chen2012_<fig>_kn<Kn>.csv.

    source ~/DSMC-GPR/rarefied-surrogate/env.sh
    ml system poppler/0.47.0          # pdftops; load after env.sh (it resets modules)
    python3 ~/DSMC-GPR/scripts/ellipse_figures/digitize_chen2012.py
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ps_paths  # noqa: E402

PDF = os.path.expanduser('~/DSMC-GPR/docs/papers/shock_driven_ellipse.pdf')
OUT = os.path.expanduser('~/DSMC-GPR/docs/figures/ellipse/data')

# PDF page (1-based) -> panels. Each panel is picked by the curve-bbox lower-left corner (page coordinates, pt)
# and carries the values of its major ticks in increasing page coordinate (left->right, bottom->top).
PANELS = {
    16: [  # Fig. 12, trajectories: X (m), Y (m)
        dict(name='traj_kn0.001', ll=(120, 553), xv=np.arange(0, 3.01, 0.5), yv=np.arange(-0.025, 1e-9, 0.005)),
        dict(name='traj_kn0.1', ll=(305, 543), xv=[0, 0.5, 1.0], yv=np.arange(-0.014, 1e-9, 0.002)),
        dict(name='traj_kn1', ll=(236, 375), xv=np.arange(0, 0.0121, 0.002), yv=np.arange(-0.0025, 1e-9, 0.0005)),
    ],
    17: [  # Fig. 13, force in x: t (s), Fx (N, per 1 m span)
        dict(name='force_kn0.001', ll=(132, 552), xv=[0, 0.001, 0.002, 0.003], yv=[0, 50, 100, 150, 200]),
        dict(name='force_kn0.1', ll=(296, 552), xv=np.arange(0, 0.0121, 0.002), yv=[2.0, 2.5, 3.0]),
        dict(name='force_kn1', ll=(239, 396), xv=[0, 0.001, 0.002, 0.003], yv=np.arange(0.26, 0.3601, 0.02)),
    ],
    18: [  # Fig. 14, torque: t (s), M_z (N m, per 1 m span)
        dict(name='torque_kn0.001', ll=(120, 561), xv=[0, 0.001, 0.002, 0.003], yv=np.arange(-0.3, 0.5001, 0.1)),
        dict(name='torque_kn0.1', ll=(303, 564), xv=np.arange(0, 0.0121, 0.002), yv=np.arange(-0.004, 0.00401, 0.002)),
        dict(name='torque_kn1', ll=(238, 382), xv=[0, 0.001, 0.002, 0.003], yv=np.arange(0, 0.000501, 0.0001)),
    ],
}
COLS = {'traj': 'x_m,y_m', 'force': 't_s,fx_N', 'torque': 't_s,mz_Nm'}


def axes_and_ticks(P, c):
    """Axis origin and major ticks (3.08 pt long, vs 1.85 pt minor) of the panel holding curve c."""
    lo, hi = c.min(0), c.max(0)
    segs = [p for p in P if len(p) == 2]
    H = [s for s in segs if abs(s[0, 1] - s[1, 1]) < 0.01 and abs(s[0, 0] - s[1, 0]) > 60
         and s[:, 0].min() < lo[0] + 3 and s[:, 0].max() > hi[0] - 3 and abs(s[0, 1] - lo[1]) < 60]
    V = [s for s in segs if abs(s[0, 0] - s[1, 0]) < 0.01 and abs(s[0, 1] - s[1, 1]) > 60
         and s[:, 1].min() < lo[1] + 3 and s[:, 1].max() > hi[1] - 3 and abs(s[0, 0] - lo[0]) < 60]
    xaxis = min(H, key=lambda s: abs(s[0, 1] - lo[1]))
    yaxis = min(V, key=lambda s: abs(s[0, 0] - lo[0]))
    y0, x0 = xaxis[0, 1], yaxis[0, 0]
    x1, y1 = xaxis[:, 0].max(), yaxis[:, 1].max()
    xt = sorted({round(s[0, 0], 3) for s in segs if abs(s[0, 0] - s[1, 0]) < 0.01 and abs(s[:, 1].min() - y0) < 0.05
                 and 2.5 < abs(s[0, 1] - s[1, 1]) < 4 and x0 - 0.1 <= s[0, 0] <= x1 + 0.1})
    yt = sorted({round(s[0, 1], 3) for s in segs if abs(s[0, 1] - s[1, 1]) < 0.01 and abs(s[:, 0].min() - x0) < 0.05
                 and 2.5 < abs(s[0, 0] - s[1, 0]) < 4 and y0 - 0.1 <= s[0, 1] <= y1 + 0.1})
    return np.array(xt), np.array(yt)


def main():
    os.makedirs(OUT, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for page, panels in PANELS.items():
            ps = os.path.join(tmp, 'p%d.ps' % page)
            subprocess.run(['pdftops', '-f', str(page), '-l', str(page), PDF, ps], check=True)
            P = ps_paths.paths(ps)
            curves = [p for p in P if len(p) > 50]
            for pn in panels:
                c = min(curves, key=lambda p: np.hypot(*(p.min(0) - pn['ll'])))
                xt, yt = axes_and_ticks(P, c)
                xv, yv = np.asarray(pn['xv'], float), np.asarray(pn['yv'], float)
                assert len(xt) == len(xv) and len(yt) == len(yv), (pn['name'], xt, yt)
                ax_, bx = np.polyfit(xt, xv, 1)
                ay, by = np.polyfit(yt, yv, 1)
                rx = np.abs(ax_ * xt + bx - xv).max() / np.ptp(xv)
                ry = np.abs(ay * yt + by - yv).max() / np.ptp(yv)
                d = np.column_stack([ax_ * c[:, 0] + bx, ay * c[:, 1] + by])
                fn = os.path.join(OUT, 'chen2012_%s.csv' % pn['name'])
                head = 'Chen et al. 2012 JCP 231:6643, digitized from PDF vector paths (%s)\n%s' % (
                    {16: 'Fig. 12', 17: 'Fig. 13', 18: 'Fig. 14'}[page], COLS[pn['name'].split('_')[0]])
                np.savetxt(fn, d, delimiter=',', header=head, fmt='%.6e')
                print('%-15s %5d pts  tick-fit residual x %.1e y %.1e  first %s last %s' % (
                    pn['name'], len(d), rx, ry, d[0].round(5), d[-1].round(5)))


if __name__ == '__main__':
    main()
