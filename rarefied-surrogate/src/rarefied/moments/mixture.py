"""Per-species stage-3 histograms -> one mass-weighted station distribution (decision M18).

Stage 3 writes one `ave/histo_stations` file per species for a mixture (hist_<sp>.<step>.bin,
listed with the species masses in stations.json `hist_species`), or one unfiltered file
(hist.<step>.bin) for a single-species gas. Per station s and species i, with W_i the
weighted counts (physical molecules summed over samples) and A the station gas area:
    n_i   = sum(W_i incl. edge bins) / (nsamples A)
    rho   = sum_i m_i n_i,   n = sum_i n_i,   m_mix = rho / n
    f_rho = sum_i m_i W_i / sum_i m_i sum(W_i)       (interior bins; the mass-weighted pmf)
so the mass, momentum and translational-energy fluxes of the mixture are those of a
single gas of density rho with distribution f_rho:
    p_nn = rho <v_n^2>,  tau = rho <v_t v_n>_in,  e = -rho/2 <|v|^2 v_n>.
Its second moment is k T / m_mix per axis (a mass-weighted mix of species Maxwellians at
one T), so the base Maxwellian uses sigma^2 = k T / m_mix. A single-species gas reduces
to the previous argon path exactly (m_mix = m, f_rho = the species pmf).
"""

import json
import os

import numpy as np

from rarefied.flow import gas as GAS
from rarefied.io import histo_stations as H

_GRID = ("lo", "hi", "nbins", "nb", "nsamples", "nstations", "step")


def species_files(out_dir, meta, case_dir=None):
    """[(species, mass, prefix)] of a stage-3 output; pre-mixture outputs (no `hist_species`)
    are one unfiltered file of the case's gas."""
    if meta.get("hist_species"):
        return [(h["species"], float(h["mass"]), h["prefix"]) for h in meta["hist_species"]]
    name = meta.get("gas")
    if name is None and case_dir is not None and os.path.exists(os.path.join(case_dir, "case_gas.json")):
        name = json.load(open(os.path.join(case_dir, "case_gas.json")))["gas"]
    g = GAS.get(name or "argon")
    if len(g.species) != 1:
        raise ValueError("%s: gas %s has %d species but stations.json lists no per-species histograms"
                         % (out_dir, g.name, len(g.species)))
    sp, m, _ = g.species[0]
    return [(sp, m, "hist")]


class Stations:
    """The per-species histogram files of one stage-3 output, combined station by station."""

    def __init__(self, out_dir, meta, case_dir=None, step=None, block=None):
        """The whole sampling window by default. A set sampled in batch-means blocks (meta n_blocks > 1,
        readiness L28) is summed over its blocks, which equals the single-window histogram; `block` = k
        reads block k alone (0-based), `step` one output file."""
        nbk = int(meta.get("n_blocks", 1))
        if step is not None:
            steps = [step]
        elif nbk > 1:
            steps = meta["block_steps"] if block is None else [meta["block_steps"][block]]
        else:
            if block not in (None, 0):
                raise ValueError("%s has no batch-means blocks" % out_dir)
            steps = [meta["sample_steps"][1]]
        self.species = species_files(out_dir, meta, case_dir)
        self.files = {}
        for sp, m, pre in self.species:
            f = None
            for st_ in steps:
                g = H.read(os.path.join(out_dir, "%s.%d.bin" % (pre, st_)))
                f = g if f is None else H.add(f, g)
            self.files[sp] = f
        hdr0, sts0 = self.files[self.species[0][0]]
        for sp, _, _ in self.species[1:]:
            hdr, sts = self.files[sp]
            bad = [k for k in _GRID if hdr[k] != hdr0[k]]
            if bad:
                raise ValueError("species %s histogram differs from %s in %s" % (sp, self.species[0][0], bad))
            if [s["id"] for s in sts] != [s["id"] for s in sts0]:
                raise ValueError("species %s histogram has a different station list" % sp)
        self.hdr = hdr0
        self.ids = [s["id"] for s in sts0]
        self.index = {k: i for i, k in enumerate(self.ids)}

    def edge_fractions(self):
        """{species: {station id: edge-bin weight fraction}}."""
        nb = self.hdr["nb"]
        return {sp: {s["id"]: H.edge_fraction(s, nb) for s in self.files[sp][1]} for sp, _, _ in self.species}

    def station(self, sid, area, number_pmf=False):
        """Mass-weighted pmf (interior bins, sums to 1) and densities of station `sid`; with
        `number_pmf` also the number-weighted pmf (for number fluxes, e.g. nflux_incident)."""
        nb, ns = self.hdr["nb"], self.hdr["nsamples"]
        W = Wn = None
        n_sp, raw = {}, {}
        for sp, m, _ in self.species:
            st = self.files[sp][1][self.index[sid]]
            n_sp[sp] = st["total_weight"] / (ns * area)
            raw[sp] = int(st["total_raw"])
            w = H.dense(st, nb, "weight")[1:-1, 1:-1, 1:-1]
            if number_pmf:
                Wn = w.copy() if Wn is None else Wn + w
            w *= m
            W = w if W is None else W + w
        mass = dict((sp, m) for sp, m, _ in self.species)
        rho = sum(mass[sp] * n_sp[sp] for sp in n_sp)
        n = sum(n_sp.values())
        tot = W.sum()
        pmf = W / tot if tot > 0 else W
        out = {"pmf": pmf, "rho": rho, "n": n, "m_mix": rho / n if n > 0 else float("nan"),
               "n_species": n_sp, "raw_species": raw}
        if number_pmf:
            out["pmf_number"] = Wn / Wn.sum() if Wn.sum() > 0 else Wn
        if "emom" in self.files[self.species[0][0]][1][self.index[sid]]:
            out["rot"] = self.internal(sid, area)
        return out

    def internal(self, sid, area):
        """Internal-energy sampling (fix keyword erot, version-2 files), species summed (energies are
        per molecule, so no mass weighting). Halves: 0 incoming (v_n < 0), 1 outgoing. Per unit area
        and time: Gamma_h = S w|v_n| / (N A), E_rot_h = S w|v_n| erot / (N A) (flux-weighted, i.e. the
        rotational energy the half carries through the station); n_h = S w / (N A); <erot>_h = density-
        weighted mean; ehist = species-summed weighted erot/k_B histogram (2 x (ne + 1))."""
        ns = self.hdr["nsamples"] * area
        M = sum(self.files[sp][1][self.index[sid]]["emom"] for sp, _, _ in self.species)
        Hs = sum(self.files[sp][1][self.index[sid]]["ehist"] for sp, _, _ in self.species)
        k = 1.380649e-23
        half = []
        for h in (0, 1):
            m = M[h]
            half.append({"n": m[0] / ns, "Gamma": m[1] / ns, "E_rot": m[3] / ns, "E_vib": m[6] / ns,
                         "erot_mean_K": m[2] / m[0] / k if m[0] > 0 else float("nan"),
                         "erot_flux_mean_K": m[3] / m[1] / k if m[1] > 0 else float("nan"),
                         "erot_flux_rms_K": np.sqrt(m[4] / m[1]) / k if m[1] > 0 else float("nan")})
        return {"in": half[0], "out": half[1], "ehist": Hs, "emax_K": self.hdr["emax"], "ne": self.hdr["ne"]}
