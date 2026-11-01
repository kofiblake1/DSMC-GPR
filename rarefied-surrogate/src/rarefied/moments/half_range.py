"""Separable Hermite fits about a GIVEN reference Maxwellian: full range
(modality A) and half range (modality B).

Full range (A). `fit_full(pmf, c, mean, var, K)` is the same orthogonal
projection as hermite.fit_hermite_distribution_3d(type=2) -- probabilists'
Hermite H_k, coefficients sum(pmf H_k H_l H_m) / (k! l! m!) -- computed as one
tensor contraction (identical coefficients to round-off, ~1000x faster). It
returns the same dict, so reconstruct.flux.fast_* evaluate its moments.

Half range (B). f = f_in (v_n < 0) + f_out (v_n > 0), each
    f_h = w_h * phi(xi) * omega(x) * phi(zeta) * sum c_klm p_k(xi) q_l(x) p_m(zeta),
xi = (v_t - mu_t)/s_t, zeta = (v_z - mu_z)/s_z, x = |v_n|/s_n, p_k orthonormal
Hermite (standard normal weight phi), q_l orthonormal on x >= 0 for the
half-normal weight omega(x) = sqrt(2/pi) exp(-x^2/2) (three-term recurrence on a
fine quadrature; orthonormal to ~1e-15). The reference (mu_t, s_t, mu_z, s_z,
s_n) is given per half -- for the incoming half the CFD Maxwellian, for the
outgoing half the wall Maxwellian. Coefficients are projections of the
histogram (bin probabilities at bin centres), one contraction per half, and
moments are coefficients times 1D integral tables. Polynomial moments of the
half (Gamma_in, p_nn, tau incoming, energy flux) are exact once their degree is
included: K >= 2 for Gamma_in and Cf, K >= 3 for Cp, K >= 4 for Ch.
"""

from functools import lru_cache
from math import factorial

import numpy as np

_XQ, _WQ = np.polynomial.legendre.leggauss(400)          # x in [0, 12]
_XQ = 6.0 * (_XQ + 1.0)
_WQ = 6.0 * _WQ
_OMEGA = np.sqrt(2 / np.pi) * np.exp(-0.5 * _XQ ** 2)
_GX, _GW = np.polynomial.hermite_e.hermegauss(80)
_GW = _GW / np.sqrt(2 * np.pi)


@lru_cache(maxsize=None)
def _half_recurrence(K):
    """(a_l, b_l): q_{l+1} = ((x - a_l) q_l - b_l q_{l-1}) / b_{l+1}, orthonormal."""
    a, b = np.zeros(K), np.zeros(K + 1)
    q_prev, q = np.zeros_like(_XQ), np.ones_like(_XQ)
    b[0] = np.sqrt(np.sum(_WQ * _OMEGA * q * q))
    q = q / b[0]
    for l in range(K):
        a[l] = np.sum(_WQ * _OMEGA * _XQ * q * q)
        r = (_XQ - a[l]) * q - (b[l] if l else 0.0) * q_prev
        b[l + 1] = np.sqrt(np.sum(_WQ * _OMEGA * r * r))
        q_prev, q = q, r / b[l + 1]
    return a, b


def half_poly(x, K):
    """q_0..q_{K-1}(x), orthonormal w.r.t. omega on [0, inf)."""
    a, b = _half_recurrence(K)
    out = np.zeros((K, len(x)))
    q_prev, q = np.zeros_like(x, dtype=float), np.ones_like(x, dtype=float) / b[0]
    for l in range(K):
        out[l] = q
        r = (x - a[l]) * q - (b[l] if l else 0.0) * q_prev
        q_prev, q = q, r / b[l + 1]
    return out


def herm_orthonormal(x, K):
    """He_k(x) / sqrt(k!), k < K."""
    out = np.zeros((K, len(x)))
    out[0] = 1.0
    if K > 1:
        out[1] = x
    for k in range(2, K):
        out[k] = x * out[k - 1] - (k - 1) * out[k - 2]
    return out / np.sqrt([factorial(k) for k in range(K)])[:, None]


def herm_prob(x, K):
    """Probabilists' He_k(x) (unnormalized, as hermite.hermite_polynomial)."""
    out = np.zeros((K, len(x)))
    out[0] = 1.0
    if K > 1:
        out[1] = x
    for k in range(2, K):
        out[k] = x * out[k - 1] - (k - 1) * out[k - 2]
    return out


# ---------------------------------------------------------------- full range
def fit_full(pmf, c, mean, var, K):
    """Separable equivalent of fit_hermite_distribution_3d(type=2, mean, var, n_terms=K).
    pmf: (nb, nb, nb) over (t, n, z) bin centres c."""
    s = [np.sqrt(v) for v in var]
    H = [herm_prob((c - m) / sd, K) for m, sd in zip(mean, s)]
    C = np.einsum("ijk,ai,bj,ck->abc", pmf / pmf.sum(), H[0], H[1], H[2], optimize=True)
    f = np.array([factorial(k) for k in range(K)], float)
    C = C / (f[:, None, None] * f[None, :, None] * f[None, None, :])
    return {"terms": C, "mean_T": mean[0], "mean_N": mean[1], "mean_Z": mean[2],
            "var_T": var[0], "var_N": var[1], "var_Z": var[2]}


# ---------------------------------------------------------------- half range
def _full_table(K, mu, s, pmax=3):
    P = herm_orthonormal(_GX, K)
    return np.array([[np.sum(_GW * (mu + s * _GX) ** p * P[k]) for p in range(pmax + 1)] for k in range(K)])


def _half_table(K, s, pmax=3):
    Q = half_poly(_XQ, K)
    return np.array([[np.sum(_WQ * _OMEGA * (s * _XQ) ** p * Q[l]) for p in range(pmax + 1)] for l in range(K)])


def own_reference(pmf, c, sel):
    """The half's own (mu_t, s_t, mu_z, s_z, s_n) -- for diagnostics; targets use CFD/wall references."""
    P = pmf[:, sel, :]
    P = P / P.sum()
    pt, pz, pn = P.sum((1, 2)), P.sum((0, 1)), P.sum((0, 2))
    mu_t, mu_z = (pt * c).sum(), (pz * c).sum()
    return (mu_t, np.sqrt((pt * (c - mu_t) ** 2).sum()), mu_z, np.sqrt((pz * (c - mu_z) ** 2).sum()),
            np.sqrt((pn * c[sel] ** 2).sum()))


def fit_half(pmf, c, sel, sign, K, ref):
    """One half (sel: mask on the n axis; sign -1 incoming, +1 outgoing) about
    ref = (mu_t, s_t, mu_z, s_z, s_n). Returns dict with weight w (fraction of
    the distribution in this half), coefficients C and the moment tables."""
    P = pmf[:, sel, :]
    w = float(P.sum() / pmf.sum())
    if w <= 0:
        return None
    P = P / P.sum()
    mu_t, s_t, mu_z, s_z, s_n = ref
    Pt, Pz = herm_orthonormal((c - mu_t) / s_t, K), herm_orthonormal((c - mu_z) / s_z, K)
    Qn = half_poly(np.abs(c[sel]) / s_n, K)
    C = np.einsum("ijk,ai,bj,ck->abc", P, Pt, Qn, Pz, optimize=True)
    return {"w": w, "C": C, "sign": sign, "ref": tuple(float(v) for v in ref),
            "At": _full_table(K, mu_t, s_t), "Az": _full_table(K, mu_z, s_z), "Bn": _half_table(K, s_n)}


def half_moment(h, pt, pn, pz):
    """int v_t^pt v_n^pn v_z^pz f_h (fraction-weighted; v_n = sign * s_n x)."""
    if h is None:
        return 0.0
    return h["w"] * (h["sign"] ** pn) * float(np.einsum("abc,a,b,c->", h["C"], h["At"][:, pt],
                                                        h["Bn"][:, pn], h["Az"][:, pz]))


def half_fluxes(h_in, h_out, n_i, m):
    """Wall fluxes from the two halves: Gamma_in, p_nn, tau (incoming), energy flux into the wall."""
    tot = lambda a, b, c_: half_moment(h_in, a, b, c_) + half_moment(h_out, a, b, c_)
    return {"Gin": -n_i * half_moment(h_in, 0, 1, 0),
            "pn": m * n_i * tot(0, 2, 0),
            "pt": m * n_i * half_moment(h_in, 1, 1, 0),
            "e": -0.5 * m * n_i * (tot(2, 1, 0) + tot(0, 3, 0) + tot(0, 1, 2)),
            "e_in": -0.5 * m * n_i * (half_moment(h_in, 2, 1, 0) + half_moment(h_in, 0, 3, 0)
                                      + half_moment(h_in, 0, 1, 2))}
