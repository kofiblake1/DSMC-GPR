"""Reader for SPARTA `fix ave/histo_stations` output (prefix.<step>.bin).

Layout (little-endian; see fix_ave_histo_stations.h): header, then per station
the nonzero bins of its 3D (v_t, v_n, v_z) histogram as flat indices into an
nb^3 grid (nb = nbins + 2: one below/above edge bin per axis), weighted counts
(fnum x cell weight, i.e. physical molecules summed over samples) and raw
particle counts.

Version 2 (fix keyword `erot NE EMAX`): the header adds nmom, ne, emax and every station adds
`emom` (2 x nmom: halves 0 = incoming v_n < 0, 1 = outgoing; moments S w, S w|v_n|, S w erot,
S w|v_n| erot, S w|v_n| erot^2, S w evib, S w|v_n| evib) and `ehist` (2 x (ne + 1): weighted
erot/k_B histogram on [0, emax] K, last bin = overflow).
"""

import numpy as np

_HDR = np.dtype([("magic", "S8"), ("version", "<i4"), ("step", "<i8"), ("nsamples", "<i8"),
                 ("lo", "<f8"), ("hi", "<f8"), ("nbins", "<i4"), ("nb", "<i4"),
                 ("nstations", "<i4"), ("weightflag", "<i4")])
_ST = np.dtype([("id", "<i4"), ("nnz", "<i8"), ("total_weight", "<f8"), ("total_raw", "<i8"),
                ("frame", "<f8", 4)])


def read(path):
    """Returns (header dict, list of station dicts with sparse bins)."""
    buf = open(path, "rb").read()
    h = np.frombuffer(buf, _HDR, count=1)[0]
    if h["magic"] != b"HSTATION":
        raise ValueError("%s is not an ave/histo_stations file" % path)
    hdr = {k: (h[k].item() if k != "magic" else "HSTATION") for k in _HDR.names}
    off = _HDR.itemsize
    nmom = ne = 0
    if hdr["version"] >= 2:
        nmom, ne = (int(x) for x in np.frombuffer(buf, "<i4", count=2, offset=off)); off += 8
        hdr["emax"] = float(np.frombuffer(buf, "<f8", count=1, offset=off)[0]); off += 8
        hdr["nmom"], hdr["ne"] = nmom, ne
    stations = []
    for _ in range(hdr["nstations"]):
        s = np.frombuffer(buf, _ST, count=1, offset=off)[0]; off += _ST.itemsize
        nnz = int(s["nnz"])
        flat = np.frombuffer(buf, "<u4", count=nnz, offset=off); off += 4 * nnz
        w = np.frombuffer(buf, "<f8", count=nnz, offset=off); off += 8 * nnz
        raw = np.frombuffer(buf, "<u4", count=nnz, offset=off); off += 4 * nnz
        st = {"id": int(s["id"]), "nnz": nnz, "total_weight": float(s["total_weight"]),
              "total_raw": int(s["total_raw"]), "normal": s["frame"][:2].copy(),
              "tangent": s["frame"][2:].copy(), "flat": flat.copy(),
              "weight": w.copy(), "raw": raw.copy()}
        if nmom:
            st["emom"] = np.frombuffer(buf, "<f8", count=2 * nmom, offset=off).reshape(2, nmom).copy()
            off += 16 * nmom
            st["ehist"] = np.frombuffer(buf, "<f8", count=2 * (ne + 1), offset=off).reshape(2, ne + 1).copy()
            off += 16 * (ne + 1)
        stations.append(st)
    if off != len(buf):
        raise ValueError("%s: %d trailing bytes" % (path, len(buf) - off))
    return hdr, stations


def add(a, b):
    """Sum of two outputs (hdr, stations) of the same fix and station list (e.g. batch-means blocks of one
    window, readiness L28): bins, totals, internal-energy moments and histograms add; the header takes
    the summed nsamples and the later step."""
    ha, sa = a
    hb, sb = b
    for k in ("version", "lo", "hi", "nbins", "nb", "nstations", "weightflag"):
        if ha[k] != hb[k]:
            raise ValueError("cannot add histogram outputs: %s differs (%s vs %s)" % (k, ha[k], hb[k]))
    hdr = {**ha, "nsamples": ha["nsamples"] + hb["nsamples"], "step": max(ha["step"], hb["step"])}
    out = []
    for x, y in zip(sa, sb):
        if x["id"] != y["id"]:
            raise ValueError("cannot add histogram outputs: station %d vs %d" % (x["id"], y["id"]))
        flat, inv = np.unique(np.concatenate((x["flat"], y["flat"])), return_inverse=True)
        w = np.bincount(inv, np.concatenate((x["weight"], y["weight"])), len(flat))
        raw = np.bincount(inv, np.concatenate((x["raw"], y["raw"])).astype(float), len(flat))
        st = {**x, "nnz": len(flat), "flat": flat.astype(np.uint32), "weight": w, "raw": np.rint(raw).astype(np.uint32),
              "total_weight": x["total_weight"] + y["total_weight"], "total_raw": x["total_raw"] + y["total_raw"]}
        for k in ("emom", "ehist"):
            if k in x:
                st[k] = x[k] + y[k]
        out.append(st)
    return hdr, out


def dense(station, nb, kind="weight"):
    """Dense (nb, nb, nb) array indexed [t, n, z] including the edge bins."""
    H = np.zeros(nb ** 3, float)
    H[station["flat"]] = station[kind]
    return H.reshape(nb, nb, nb)


def centers(hdr):
    """Bin centres of the interior bins (edge bins excluded)."""
    w = (hdr["hi"] - hdr["lo"]) / hdr["nbins"]
    return hdr["lo"] + w * (np.arange(hdr["nbins"]) + 0.5)


def edge_fraction(station, nb):
    """Fraction of the station's weight in the out-of-range edge bins (any axis)."""
    i = np.asarray(station["flat"], np.int64)
    t, r = np.divmod(i, nb * nb)
    n, z = np.divmod(r, nb)
    out = (t == 0) | (t == nb - 1) | (n == 0) | (n == nb - 1) | (z == 0) | (z == nb - 1)
    return float(station["weight"][out].sum()) / max(float(station["weight"].sum()), 1e-300)
