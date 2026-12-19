"""Free-molecular (collisionless) force and torque on a 2-D ellipse, fully diffuse wall (Schaaf & Chambre panel
formulas; a convex body has no self-shadowing). Reference for the Kn = 1 case.
Usage: python3 free_molecular.py   -> table of Fx, Fy, Mz vs axis angle for the Chen et al. Kn=1 conditions."""
import numpy as np
from scipy.special import erf

KB, M_AR = 1.380649e-23, 6.63e-26


def ellipse_fm(phi_deg, rho=8.582e-6, U=1538.73, T=273.0, Tw=273.0, a=0.01, b=0.005, n=4000):
    """Fx, Fy [N/m], Mz [N m/m] (CCW +, about the centre) for long axis at phi_deg from +x, flow along +x."""
    s = U / np.sqrt(2 * KB * T / M_AR)
    t = np.linspace(0, 2 * np.pi, n + 1)
    ph = np.radians(phi_deg)
    R = np.array([[np.cos(ph), -np.sin(ph)], [np.sin(ph), np.cos(ph)]])
    P = (R @ np.vstack([a * np.cos(t), b * np.sin(t)])).T
    d = P[1:] - P[:-1]
    A = np.hypot(d[:, 0], d[:, 1])
    tang = d / A[:, None]
    nrm = np.column_stack([tang[:, 1], -tang[:, 0]])  # outward for CCW ordering
    mid = 0.5 * (P[1:] + P[:-1])
    u = np.array([1.0, 0.0])
    g = -(nrm @ u)                       # cos of angle between flow and inward normal
    tt = u - (nrm @ u)[:, None] * nrm    # tangential part of flow direction (vector)
    q = rho * U ** 2 / (2 * s ** 2)
    sg = s * g
    p = q * ((1 / np.sqrt(np.pi) * sg + 0.5 * np.sqrt(Tw / T)) * np.exp(-sg ** 2)
             + ((sg ** 2 + 0.5) + 0.5 * np.sqrt(np.pi * Tw / T) * sg) * (1 + erf(sg)))
    tau = q * s / np.sqrt(np.pi) * (np.exp(-sg ** 2) + np.sqrt(np.pi) * sg * (1 + erf(sg)))
    F = (-p[:, None] * nrm + tau[:, None] * tt) * A[:, None]
    M = (mid[:, 0] * F[:, 1] - mid[:, 1] * F[:, 0]).sum()
    return F[:, 0].sum(), F[:, 1].sum(), M


if __name__ == '__main__':
    print('phi   Fx[N/m]   Fy[N/m]   Mz[N m/m]')
    for phi in (45, 47, 50, 52, 55, 60, 62, 70, 80, 90):
        print('%3d  %8.4f  %8.4f  %+.3e' % ((phi,) + ellipse_fm(phi)))
