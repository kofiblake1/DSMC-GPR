"""U.S. Standard Atmosphere 1976, 80-120 km (geometric altitude).

AERO-F's own USStandardAtmosphere stops at 86 km, and above 86 km the 1976
standard is not closed-form: it integrates the diffusive separation of N2, O2,
O, Ar, He and H. So:

  * 80-86 km : the closed-form lower-atmosphere layer (geopotential 71-84.852
               km, molecular-temperature lapse -2.0 K/km). The kinetic/molecular
               temperature difference here is < 0.05 % and is ignored.
  * 86-120 km: the standard's published Table I values at the nodes below,
               with the standard's exact KINETIC temperature profile between
               them (isothermal 86-91 km, elliptical 91-110 km, linear 12 K/km
               110-120 km), and log-linear interpolation of pressure and linear
               interpolation of mean molecular weight. Density then follows from
               the gas law, so (T, p, rho, M) stay mutually consistent.

The node values were checked against p = rho R* T / M to < 0.1 %. Interpolation
error between 5 km nodes is ~1 % in p and rho.
"""

import numpy as np

R_STAR = 8314.32          # J/(kmol K), the 1976 standard's gas constant
G0 = 9.80665
R0 = 6356.766e3           # m, effective Earth radius used for geopotential
M0 = 28.9644              # kg/kmol, sea-level mean molecular weight

# geometric altitude [km], kinetic T [K], p [Pa], mean molecular weight [kg/kmol]
_TABLE = np.array([
    (86.0, 186.87, 3.7338e-1, 28.95),
    (90.0, 186.87, 1.8359e-1, 28.91),
    (95.0, 188.42, 7.5966e-2, 28.73),
    (100.0, 195.08, 3.2011e-2, 28.40),
    (105.0, 208.84, 1.4477e-2, 27.89),
    (110.0, 240.00, 7.1042e-3, 27.27),
    (115.0, 300.00, 4.0096e-3, 26.68),
    (120.0, 360.00, 2.5382e-3, 26.20),
])

Z_MIN, Z_MAX = 80.0, 120.0


def _kinetic_T_above_86(z_km):
    if z_km <= 91.0:
        return 186.8673
    if z_km <= 110.0:
        Tc, A, a = 263.1905, -76.3232, -19.9429
        return Tc + A * np.sqrt(1.0 - ((z_km - 91.0) / a) ** 2)
    return 240.0 + 12.0 * (z_km - 110.0)


def _lower(z_km):
    """Closed form on the 71-84.852 km geopotential layer (covers 80-86 km)."""
    H = R0 * z_km * 1e3 / (R0 + z_km * 1e3)          # geopotential altitude, m
    Hb, Tb, pb, L = 71.0e3, 214.65, 3.956420, -2.0e-3
    T = Tb + L * (H - Hb)
    p = pb * (Tb / T) ** (G0 * M0 / (R_STAR * L))
    return T, p, M0


def ussa1976(z_km):
    """(T [K], p [Pa], rho [kg/m^3], M [kg/kmol]) at geometric altitude z_km."""
    z_km = float(z_km)
    if not Z_MIN <= z_km <= Z_MAX:
        raise ValueError("altitude %.3f km outside the %g-%g km table" % (z_km, Z_MIN, Z_MAX))
    if z_km < 86.0:
        T, p, M = _lower(z_km)
    else:
        z = _TABLE[:, 0]
        p = float(np.exp(np.interp(z_km, z, np.log(_TABLE[:, 2]))))
        M = float(np.interp(z_km, z, _TABLE[:, 3]))
        T = float(_kinetic_T_above_86(z_km))
    rho = p * M / (R_STAR * T)
    return T, p, rho, M
