"""Freestream air for the DSMC/CFD campaign: non-reacting N2/O2.

The DSMC gas is SPARTA's stock N2 + O2 (~/sparta-20Jan2025/data/air.species,
air.vss) at the sea-level mole fractions 0.79 / 0.21, with rotational energy
exchange, so gamma = 1.4 to match AERO-F's perfect-gas air. Above ~86 km the
real atmosphere carries atomic O and its mean molecular weight drops (26.2 at
120 km); this model keeps N2/O2 and matches the standard atmosphere's DENSITY
and TEMPERATURE, so the model pressure rho*R*T is up to ~10 % below the
standard's at 120 km (both are recorded in the manifest).

Mean free path and collision time use a single effective VHS "air" molecule
(Bird 1994, Table A1: mu_ref = 1.719e-5 Pa s at 273 K, omega = 0.77) with the
mixture mass. These are estimates for sizing grids and time steps, not the
per-species values SPARTA computes.
"""

import numpy as np

from rarefied.sparta.deck import K_B, vhs_mfp, vhs_mu

M_N2, M_O2 = 4.65e-26, 5.31e-26        # kg, SPARTA air.species
X_N2, X_O2 = 0.79, 0.21
M_AIR = X_N2 * M_N2 + X_O2 * M_O2      # 4.789e-26 kg (28.84 amu)
R_AIR = K_B / M_AIR                    # 288.3 J/(kg K)
GAMMA = 1.4
MU_REF, T_REF, OMEGA = 1.719e-5, 273.0, 0.77


def mu(T):
    return vhs_mu(T, MU_REF, T_REF, OMEGA)


def mfp(rho, T):
    """VHS mean free path [m]."""
    return vhs_mfp(rho, T, mu(T), OMEGA, m=M_AIR)


def mean_speed(T):
    """Mean thermal speed c_bar = sqrt(8 k T / (pi m)) [m/s]."""
    return float(np.sqrt(8 * K_B * T / (np.pi * M_AIR)))


def mct(rho, T):
    """Mean collision time lambda / c_bar [s]."""
    return mfp(rho, T) / mean_speed(T)


def sound_speed(T):
    return float(np.sqrt(GAMMA * R_AIR * T))


def pitot_pressure_ratio(M, g=GAMMA):
    """Rayleigh pitot formula: stagnation pressure behind a normal shock / p_inf."""
    a = ((g + 1) ** 2 * M ** 2 / (4 * g * M ** 2 - 2 * (g - 1))) ** (g / (g - 1))
    return float(a * (1 - g + 2 * g * M ** 2) / (g + 1))
