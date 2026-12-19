"""Rigid-body kinematics of the shock-driven ellipse for DSMC-FEM (summer 2026 runs) and Chen et al. 2012.

DSMC-FEM: centre and rotation from the rigid fit of AERO-S gdisplac (data/dsmcfem_kn<Kn>_rigid.csv, every 1e-4 s);
torque M = I theta'' by central differences (the runs did not write the torque).
Chen et al.: the paper gives F_x(t), M_z(t) and the trace y(x), but not x(t) or theta(t). They are reconstructed
with the paper's ellipse (density 1 kg/m^3, a = 0.01, b = 0.005): x(t) = double integral of F_x/m, which
reproduces the trace's end point (1.388 m vs 1.387 m at Kn = 0.1); y(t) = trace evaluated at x(t);
theta(t) = double integral of M_z/I.
Angles: theta is the rotation from the initial attitude, counter-clockwise positive; the long axis starts at
+45 deg from the flow direction (+x).
"""
import os

import numpy as np

D = os.path.expanduser('~/DSMC-GPR/docs/figures/ellipse/data')
A, B = 0.01, 0.005                      # semi-axes [m]
M_E = np.pi * A * B * 1.0               # mass per m span, density 1 kg/m^3
I_E = M_E * (A ** 2 + B ** 2) / 4.0     # polar moment per m span
I_MESH = 4.8995e-9                      # AERO-S mesh polar moment (ellipse_data.py)
PHI0 = 45.0                             # initial long-axis angle [deg]
# Spurious rotational stiffness of the LINEAR AERO-S model, k = -sum(r0 . f), from free-molecular panel loads
# at the initial attitude (free_molecular.py); the Kn = 0.1 value is the same estimate scaled by density.
K_LIN = {'1': 2.08e-3, '0.1': 2.08e-2}


def ours(kn):
    r = np.loadtxt(os.path.join(D, 'dsmcfem_kn%s_rigid.csv' % kn), delimiter=',')
    t, xc, yc, th = r[:, 0], r[:, 1], r[:, 2], np.radians(r[:, 3])
    dt = t[1] - t[0]
    mz = I_MESH * (th[2:] - 2 * th[1:-1] + th[:-2]) / dt ** 2
    return dict(t=t, x=xc, y=yc, th=th, tm=t[1:-1], mz=mz)


def paper(kn, n=4000):
    load = lambda q: np.loadtxt(os.path.join(D, 'chen2012_%s_kn%s.csv' % (q, kn)), delimiter=',')
    f, m, tr = load('force'), load('torque'), load('traj')
    t = np.linspace(0, min(f[-1, 0], m[-1, 0]), n)
    h = t[1] - t[0]

    def dbl(a):  # double integral from rest, trapezoidal
        v = np.concatenate([[0], np.cumsum(0.5 * (a[1:] + a[:-1]) * h)])
        return np.concatenate([[0], np.cumsum(0.5 * (v[1:] + v[:-1]) * h)])
    x = dbl(np.interp(t, f[:, 0], f[:, 1]) / M_E)
    o = np.argsort(tr[:, 0])
    y = np.interp(x, tr[o, 0], tr[o, 1])
    th = dbl(np.interp(t, m[:, 0], m[:, 1]) / I_E)
    return dict(t=t, x=x, y=y, th=th, tm=m[:, 0], mz=m[:, 1], fx=f)


def outline(xc, yc, th, n=120):
    s = np.linspace(0, 2 * np.pi, n)
    ph = np.radians(PHI0) + th
    ex, ey = A * np.cos(s), B * np.sin(s)
    return xc + ex * np.cos(ph) - ey * np.sin(ph), yc + ex * np.sin(ph) + ey * np.cos(ph)
