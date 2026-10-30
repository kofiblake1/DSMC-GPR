"""Gas registry for the pipeline: species masses and the mean free path, per gas name.

One place that maps a case's gas name ("argon", "air"; case_gas.json `gas`, AERO-F
case.json `flow.gas`) to what the post-processing needs:
  * species   : [(name, mass kg, freestream mole fraction)], in SPARTA species order;
  * m_mean    : number-weighted mean molecular mass sum x_s m_s (rho = n m_mean);
  * mfp(rho, T): the CFD-side mean free path used for slip / jump and Kn_GLL.

Mean free path:
  * argon keeps rarefied.flow.argon.mfp (VHS from mu_ref, the definition every argon
    result so far used);
  * air uses SPARTA's own definition (compute lambda/grid, Bird 1994 eq. 4.77) with the
    VSS parameters of SPARTA's air.vss and the freestream composition, so the CFD lambda
    matches the DSMC lambda that sizes the stations:
        1/lambda_s = sum_r pi d_sr^2 n_r (T_ref,sr / T)^(omega_sr - 1/2) sqrt(1 + m_s/m_r),
        lambda     = sum_s x_s lambda_s,
    with pair parameters the arithmetic means of the species values (collide_vss.cpp).
    The CFD has no species separation, so the near-wall composition is the freestream's.

Viscosity mu(T) (for the CFD transport, fitted per case by `sutherland_fit`):
  * argon: the VHS law of rarefied.flow.argon (mu_ref 5.07e-5 Pa s at 1000 K, omega 0.734);
  * air: each species' VSS first Chapman-Enskog viscosity from SPARTA's air.vss
        mu_s = 5 (a+1)(a+2) sqrt(m k T_ref / pi) / (4 a (5-2w)(7-2w) d^2) (T/T_ref)^w
    (+2.4 % over Bird's tabulated mu_ref for N2 and O2 at 273 K: rounding of d), mixed by
    Wilke's rule at the freestream composition.
AERO-F offers only Constant, Sutherland, Prandtl (mu ~ T) and Herschel-Bulkley viscosity, so a
power law cannot be used directly: `sutherland_fit` fits mu0 T^1.5 / (T + S) over a case's own
temperature range (minimax relative error is reported).
"""

import numpy as np

from rarefied.flow import air as _air
from rarefied.flow import argon as _argon

K_B = 1.380649e-23
# SPARTA ~/sparta-20Jan2025/data/air.vss: d_ref [m], omega, T_ref [K], alpha
_VSS_AIR = {"N2": (4.07e-10, 0.74, 273.15, 1.6), "O2": (3.96e-10, 0.77, 273.15, 1.4)}


class Gas:
    def __init__(self, name, species, gamma, mfp, mu):
        self.name = name
        self.species = species
        self.gamma = gamma
        self._mfp = mfp
        self._mu = mu
        self.m_mean = float(sum(m * x for _, m, x in species))
        self.R = K_B / self.m_mean

    @property
    def names(self):
        return [s for s, _, _ in self.species]

    @property
    def masses(self):
        return {s: m for s, m, _ in self.species}

    def mfp(self, rho, T):
        """Mean free path [m] at mass density rho [kg/m^3] and temperature T [K] (arrays OK)."""
        return self._mfp(np.asarray(rho, float), np.asarray(T, float))

    def mu(self, T):
        """Dynamic viscosity [Pa s] (arrays OK)."""
        return self._mu(np.asarray(T, float))


def _air_mfp(rho, T):
    n = rho / _air.M_AIR
    sp = [("N2", _air.M_N2, _air.X_N2), ("O2", _air.M_O2, _air.X_O2)]
    lam = 0.0
    for s, ms, xs in sp:
        inv = 0.0
        for r, mr, xr in sp:
            d = 0.5 * (_VSS_AIR[s][0] + _VSS_AIR[r][0])
            om = 0.5 * (_VSS_AIR[s][1] + _VSS_AIR[r][1])
            tr = 0.5 * (_VSS_AIR[s][2] + _VSS_AIR[r][2])
            inv = inv + np.pi * d * d * xr * n * (tr / T) ** (om - 0.5) * np.sqrt(1.0 + ms / mr)
        lam = lam + xs / inv
    return lam


def _vss_mu(m, d, om, tr, al, T):
    return 5 * (al + 1) * (al + 2) * np.sqrt(m * K_B * tr / np.pi) / (4 * al * (5 - 2 * om) * (7 - 2 * om) * d * d) \
        * (T / tr) ** om


def _air_mu(T):
    """Wilke mixture of the N2 / O2 VSS viscosities at the freestream composition."""
    sp = [("N2", _air.M_N2, _air.X_N2), ("O2", _air.M_O2, _air.X_O2)]
    mus = {s: _vss_mu(m, *_VSS_AIR[s], T) for s, m, _ in sp}
    out = 0.0
    for i, mi, xi in sp:
        den = 0.0
        for j, mj, xj in sp:
            phi = (1 + np.sqrt(mus[i] / mus[j]) * (mj / mi) ** 0.25) ** 2 / np.sqrt(8 * (1 + mi / mj))
            den = den + xj * phi
        out = out + xi * mus[i] / den
    return out


def sutherland_fit(mu, T_lo, T_hi, T_split=None, w_low=1.0, n=300):
    """Two-constant Sutherland mu0 T^1.5 / (T + S) fitted to mu(T) on [T_lo, T_hi] (log-spaced),
    minimizing the max weighted relative error; errors below T_split count w_low (e.g. 0.5 below
    the wall temperature: the wall layer sets tau_w and q_w). Returns
    {"mu0", "S", "err_max", "err_above_split", "err_below_split"}."""
    from scipy.optimize import minimize
    T = np.geomspace(T_lo, T_hi, n)
    y = mu(T)
    w = np.where(T < T_split, w_low, 1.0) if T_split is not None else np.ones_like(T)

    def rel(mu0, S):
        return mu0 * T ** 1.5 / (T + S) / y - 1

    def start(S):                                     # unweighted equal-ripple scale for this S
        r = T ** 1.5 / (T + S) / y
        return 1.0 / np.sqrt(r.max() * r.min())

    S0 = min(np.geomspace(1.0, 1e4, 161), key=lambda S: np.max(w * np.abs(rel(start(S), S))))
    f = lambda q: np.max(w * np.abs(rel(np.exp(q[0]), np.exp(q[1]))))
    res = minimize(f, [np.log(start(S0)), np.log(S0)], method="Nelder-Mead",
                   options={"xatol": 1e-7, "fatol": 1e-10, "maxiter": 4000})
    mu0, S = (np.exp(res.x) if res.fun <= f([np.log(start(S0)), np.log(S0)]) else (start(S0), S0))
    e = np.abs(rel(mu0, S))
    hi = T >= (T_split if T_split is not None else T_lo)
    return {"mu0": float(mu0), "S": float(S), "err_max": float(e.max()),
            "err_above_split": float(e[hi].max()), "err_below_split": float(e[~hi].max()) if (~hi).any() else 0.0}


GASES = {
    "argon": Gas("argon", [("Ar", _argon.M, 1.0)], _argon.GAMMA, np.vectorize(_argon.mfp), _argon.mu),
    "air": Gas("air", [("N2", _air.M_N2, _air.X_N2), ("O2", _air.M_O2, _air.X_O2)], _air.GAMMA, _air_mfp,
               _air_mu),
}


def get(name):
    try:
        return GASES[name]
    except KeyError:
        raise KeyError("unknown gas %r (known: %s)" % (name, ", ".join(GASES)))
