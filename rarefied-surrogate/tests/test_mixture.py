"""Mass-weighted combination of per-species station histograms (rarefied.moments.mixture).

Synthetic N2 + O2 histograms (exact Maxwellians at one T and drift, written in the
ave/histo_stations binary layout) must give:
  1. rho = sum m_i n_i, n = sum n_i, m_mix = rho / n;
  2. a mass-weighted pmf whose per-axis variance is k T / m_mix (the base-Maxwellian
     sigma^2 used by the targets) and whose mean is the drift;
  3. a full-range Hermite fit about (drift, k T / m_mix) with c_000 = 1 and only small
     higher terms (the N2/O2 mass mix is nearly a single Maxwellian);
  4. mixture momentum flux rho <v_n^2> equal to the sum of the species fluxes;
  5. a single-species file set identical to the plain species pmf.
Also checks the edge-bin fraction. Runs anywhere (no cluster data):

    python3 tests/test_mixture.py
"""

import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from rarefied.io import histo_stations as H        # noqa: E402
from rarefied.moments import half_range as HR      # noqa: E402
from rarefied.moments import mixture as MX         # noqa: E402

K_B = 1.380649e-23
LO, HI, NB = -4000.0, 4000.0, 80
T, U = 600.0, 500.0                     # K, m/s drift along t
NS, AREA = 10, 2e-4                     # samples, station area
MASS = {"N2": 4.65e-26, "O2": 5.31e-26}
NDEN = {"N2": 7.9e19, "O2": 2.1e19}


def maxwell_counts(m, n, drift):
    w = (HI - LO) / NB
    e = LO + w * np.arange(NB + 1)
    s = np.sqrt(K_B * T / m)
    from math import erf
    cdf = lambda x, mu: 0.5 * (1 + np.vectorize(erf)((x - mu) / (s * np.sqrt(2))))
    p = [np.diff(cdf(e, mu)) for mu in drift]
    tot = n * NS * AREA                                   # molecules summed over samples
    G = np.zeros((NB + 2,) * 3)
    G[1:-1, 1:-1, 1:-1] = tot * np.einsum("a,b,c->abc", *p)
    G[0, NB // 2, NB // 2] = 1e-6 * tot                   # a little weight in an edge bin
    return G


def write(path, G, sid=0):
    nb = NB + 2
    flat = np.flatnonzero(G.ravel()).astype("<u4")
    hdr = np.zeros(1, H._HDR)
    hdr[0] = (b"HSTATION", 1, 5000, NS, LO, HI, NB, nb, 1, 1)
    st = np.zeros(1, H._ST)
    st[0] = (sid, len(flat), G.sum(), len(flat), (0.0, 1.0, 1.0, 0.0))
    with open(path, "wb") as f:
        f.write(hdr.tobytes()); f.write(st.tobytes())
        f.write(flat.tobytes()); f.write(G.ravel()[flat].astype("<f8").tobytes())
        f.write(np.ones(len(flat), "<u4").tobytes())


def main():
    drift = (U, 0.0, 0.0)
    d = tempfile.mkdtemp()
    for sp in MASS:
        write(os.path.join(d, "hist_%s.5000.bin" % sp), maxwell_counts(MASS[sp], NDEN[sp], drift))
    meta = {"sample_steps": [0, 5000],
            "hist_species": [{"species": sp, "prefix": "hist_" + sp, "mass": MASS[sp]} for sp in MASS]}
    mix = MX.Stations(d, meta)
    s = mix.station(0, AREA)
    rho = sum(MASS[k] * NDEN[k] for k in MASS)
    n = sum(NDEN.values())
    assert abs(s["rho"] / rho - 1) < 1e-6 and abs(s["n"] / n - 1) < 1e-6, (s["rho"], rho)
    m_mix = rho / n
    assert abs(s["m_mix"] / m_mix - 1) < 1e-6
    c = H.centers(mix.hdr)
    pmf = s["pmf"]
    assert abs(pmf.sum() - 1) < 1e-12
    Tg, Ng, Zg = np.meshgrid(c, c, c, indexing="ij")
    mean_t = float((pmf * Tg).sum())
    var_n = float((pmf * Ng * Ng).sum())
    w = (HI - LO) / NB
    var_expect = K_B * T / m_mix + w * w / 12            # + binning (Sheppard) variance
    print("mean v_t %.2f (drift %.0f); var_n %.4e vs kT/m_mix + w^2/12 %.4e (%.2e rel)"
          % (mean_t, U, var_n, var_expect, var_n / var_expect - 1))
    assert abs(mean_t - U) < 1.0 and abs(var_n / var_expect - 1) < 2e-3
    fit = HR.fit_full(pmf, c, drift, (K_B * T / m_mix,) * 3, 4)
    C = np.asarray(fit["terms"])
    hi = np.abs(C).copy(); hi[0, 0, 0] = 0
    print("Hermite K=4 about (drift, kT/m_mix): c000 %.6f, max |higher| %.2e" % (C[0, 0, 0], hi.max()))
    assert abs(C[0, 0, 0] - 1) < 1e-3 and hi.max() < 2e-2
    # momentum flux: mixture = sum of species
    pn_mix = rho * var_n
    pn_sp = 0.0
    for sp in MASS:
        Gi = H.dense(mix.files[sp][1][0], mix.hdr["nb"])[1:-1, 1:-1, 1:-1]
        pn_sp += MASS[sp] * NDEN[sp] * float((Gi / Gi.sum() * Ng * Ng).sum())
    print("p_nn mixture %.6e vs sum of species %.6e" % (pn_mix, pn_sp))
    assert abs(pn_mix / pn_sp - 1) < 1e-10
    ef = mix.edge_fractions()
    print("edge fractions", {k: "%.1e" % v[0] for k, v in ef.items()})
    assert all(abs(v[0] - 1e-6 / (1 + 1e-6)) < 1e-9 for v in ef.values())
    # single species: same as the plain pmf
    d1 = tempfile.mkdtemp()
    write(os.path.join(d1, "hist.5000.bin"), maxwell_counts(MASS["N2"], NDEN["N2"], drift))
    one = MX.Stations(d1, {"sample_steps": [0, 5000], "gas": "air"} | {"hist_species": [
        {"species": "N2", "prefix": "hist", "mass": MASS["N2"]}]}).station(0, AREA)
    st = H.read(os.path.join(d1, "hist.5000.bin"))[1][0]
    G1 = H.dense(st, NB + 2)[1:-1, 1:-1, 1:-1]
    assert np.allclose(one["pmf"], G1 / G1.sum(), rtol=0, atol=1e-15)
    assert abs(one["m_mix"] / MASS["N2"] - 1) < 1e-12
    check_v2()
    print("all mixture checks passed")


def check_v2():
    """Version-2 files (fix keyword erot): header nmom/ne/emax, per-station emom (2 x 7) and ehist
    (2 x (ne+1)); mixture.Stations.internal sums species and returns fluxes / temperatures."""
    nb, ne, emax = NB + 2, 50, 10000.0
    d = tempfile.mkdtemp()
    k = K_B
    for sp, Trot in (("N2", 800.0), ("O2", 800.0)):
        G = maxwell_counts(MASS[sp], NDEN[sp], (U, 0.0, 0.0))
        flat = np.flatnonzero(G.ravel()).astype("<u4")
        hdr = np.zeros(1, H._HDR); hdr[0] = (b"HSTATION", 2, 5000, NS, LO, HI, NB, nb, 1, 1)
        st = np.zeros(1, H._ST); st[0] = (0, len(flat), G.sum(), len(flat), (0.0, 1.0, 1.0, 0.0))
        W = NDEN[sp] * NS * AREA                      # molecules summed over samples
        gin, gout = 3.0e5, 2.0e5                      # S w|v_n| per half (arbitrary)
        er = k * Trot                                 # mean erot (2 dof) = k T_rot
        mom = np.array([[W / 2, W * gin, W / 2 * er, W * gin * er, W * gin * er * er * 2, 0, 0],
                        [W / 2, W * gout, W / 2 * er, W * gout * er, W * gout * er * er * 2, 0, 0]], "<f8")
        eh = np.zeros((2, ne + 1), "<f8"); eh[:, 4] = W / 2
        with open(os.path.join(d, "hist_%s.5000.bin" % sp), "wb") as f:
            f.write(hdr.tobytes()); f.write(np.array([7, ne], "<i4").tobytes()); f.write(np.array([emax], "<f8").tobytes())
            f.write(st.tobytes()); f.write(flat.tobytes()); f.write(G.ravel()[flat].astype("<f8").tobytes())
            f.write(np.ones(len(flat), "<u4").tobytes()); f.write(mom.tobytes()); f.write(eh.tobytes())
    meta = {"sample_steps": [0, 5000],
            "hist_species": [{"species": sp, "prefix": "hist_" + sp, "mass": MASS[sp]} for sp in MASS]}
    mix = MX.Stations(d, meta)
    out = mix.station(0, AREA)
    ri = out["rot"]["in"]
    ntot = sum(NDEN.values())
    assert abs(ri["Gamma"] / (ntot * 3.0e5) - 1) < 1e-12, ri["Gamma"]
    assert abs(ri["erot_flux_mean_K"] / 800.0 - 1) < 1e-12 and abs(ri["erot_mean_K"] / 800.0 - 1) < 1e-12
    assert out["rot"]["ehist"].shape == (2, ne + 1) and out["rot"]["emax_K"] == emax
    print("v2 internal-energy block: Gamma_in %.4g, T_rot,in %.1f K (expected %.4g, 800)" % (
        ri["Gamma"], ri["erot_flux_mean_K"], ntot * 3.0e5))


if __name__ == "__main__":
    main()
