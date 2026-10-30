#!/usr/bin/env python3
"""Convert a station set's ave/histo_nd text 3D histograms to one sparse .npz.

For legacy outputs only: `fix ave/histo_stations` already writes compact binary.
Reads every st<k>_3D.histo in a stage-3 output directory (last output block),
keeps the nonzero bins, and writes <dir>/stations_3D.npz with, per station k:
  flat_k (uint32, flat = (it*nb + in)*nb + iz, 0-based incl. edge bins),
  raw_k (uint32 counts), plus header arrays (ids, total, missing, step, lo, hi,
  nbins, nb) -- the same sparse layout rarefied.io.histo_stations returns.
Then re-reads the .npz and verifies, per station, that counts sum to the
file's Total-counts and that dense arrays match the text exactly. Text files
are deleted only with --delete-text and only after every check passes.

    python3 scripts/histo_to_npz.py <stage3_out_dir> [--delete-text]
"""

import argparse
import glob
import os
import re

import numpy as np


def read_text(path):
    with open(path) as f:
        lines = f.readlines()
    hdr_i = next(i for i, l in enumerate(lines) if l[:1] != "#")
    starts = [i for i in range(hdr_i, len(lines)) if lines[i][:1] != "#" and len(lines[i].split()) == 6]
    h = lines[starts[-1]].split()                       # last output block
    step, nb, total, missing = int(h[0]), int(h[1]), float(h[2]), float(h[3])
    a = np.loadtxt(lines[starts[-1] + 1: starts[-1] + 1 + nb ** 3])
    idx = a[:, :3].astype(np.int64) - 1
    flat = (idx[:, 0] * nb + idx[:, 1]) * nb + idx[:, 2]
    cnt = a[:, 6]
    nz = cnt > 0
    return {"step": step, "nb": nb, "total": total, "missing": missing,
            "flat": flat[nz].astype(np.uint32), "raw": cnt[nz].astype(np.uint32)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--lo", type=float, default=-5000.0)
    ap.add_argument("--hi", type=float, default=5000.0)
    ap.add_argument("--delete-text", action="store_true")
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.out_dir, "st*_3D.histo")),
                   key=lambda p: int(re.search(r"st(\d+)_3D", p).group(1)))
    if not files:
        raise SystemExit("no st*_3D.histo in %s" % a.out_dir)
    data, ids = {}, []
    for p in files:
        k = int(re.search(r"st(\d+)_3D", p).group(1))
        r = read_text(p)
        ids.append(k)
        data["flat_%d" % k], data["raw_%d" % k] = r["flat"], r["raw"]
        data.setdefault("total", []).append(r["total"]); data.setdefault("missing", []).append(r["missing"])
        data.setdefault("step", []).append(r["step"]); nb = r["nb"]
    out = os.path.join(a.out_dir, "stations_3D.npz")
    np.savez_compressed(out, ids=np.array(ids), total=np.array(data.pop("total")),
                        missing=np.array(data.pop("missing")), step=np.array(data.pop("step")),
                        lo=a.lo, hi=a.hi, nbins=nb - 2, nb=nb, **data)

    # verify: re-read and compare with the text, station by station
    z = np.load(out)
    ok = True
    for p, k in zip(files, ids):
        r = read_text(p)
        H1 = np.zeros(nb ** 3); H1[r["flat"]] = r["raw"]
        H2 = np.zeros(nb ** 3); H2[z["flat_%d" % k]] = z["raw_%d" % k]
        tot = float(z["total"][ids.index(k)])
        # the text header prints Total-counts with %g (6 significant digits), so
        # compare the exact bin sum with it at that precision
        if not (np.array_equal(H1, H2) and abs(H2.sum() - tot) <= 5e-6 * max(tot, 1)):
            ok = False
            print("MISMATCH station %d" % k)
    size_txt = sum(os.path.getsize(p) for p in files)
    print("%s: %d stations, %.0f MB text -> %.1f MB npz, verification %s"
          % (out, len(ids), size_txt / 1e6, os.path.getsize(out) / 1e6, "PASSED" if ok else "FAILED"))
    if ok and a.delete_text:
        for p in files:
            os.remove(p)
        print("deleted %d text files" % len(files))


if __name__ == "__main__":
    main()
