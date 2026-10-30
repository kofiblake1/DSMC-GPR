"""Argon for DSMC sizing: VHS, mu_ref = 5.07e-5 Pa s at 1000 K, omega = 0.734.

The same transport the argon-cylinder AERO-F decks were fitted to and that the
SPARTA VSS file uses (d_ref = 3.595e-10 m, alpha = 1, i.e. VHS); mass from
SPARTA's stock ar.species (6.63e-26 kg). Same function API as rarefied.flow.air.
"""

import numpy as np

from rarefied.sparta.deck import K_B, M_AR, vhs_dref, vhs_mfp, vhs_mu

M = M_AR
R = K_B / M_AR                 # 208.3 J/(kg K)
GAMMA = 5.0 / 3.0
MU_REF, T_REF, OMEGA = 5.07e-5, 1000.0, 0.734
D_REF = vhs_dref(MU_REF, T_REF, OMEGA)          # 3.595e-10 m


def mu(T):
    return vhs_mu(T, MU_REF, T_REF, OMEGA)


def mfp(rho, T):
    """VHS mean free path [m]."""
    return vhs_mfp(rho, T, mu(T), OMEGA, m=M_AR)


def mean_speed(T):
    return float(np.sqrt(8 * K_B * T / (np.pi * M_AR)))


def mct(rho, T):
    return mfp(rho, T) / mean_speed(T)


def sound_speed(T):
    return float(np.sqrt(GAMMA * R * T))


def pitot_pressure_ratio(M_inf, g=GAMMA):
    a = ((g + 1) ** 2 * M_inf ** 2 / (4 * g * M_inf ** 2 - 2 * (g - 1))) ** (g / (g - 1))
    return float(a * (1 - g + 2 * g * M_inf ** 2) / (g + 1))


def hs_mfp(n, d=4.17e-10):
    """Hard-sphere mean free path 1/(sqrt(2) pi d^2 n): the NOMINAL definition of
    the argon-cylinder Knudsen numbers (Lofthouse; old SPARTA runs)."""
    return 1.0 / (np.sqrt(2) * np.pi * d ** 2 * n)
