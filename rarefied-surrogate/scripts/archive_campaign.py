#!/usr/bin/env python3
"""Archive campaign v2 from $SCRATCH to Oak: two tar files per case plus one campaign tar, with a verified manifest.

    source env.sh
    sbatch -p cfarhat -N 1 -c 8 --mem=32G -t 08:00:00 --wrap "python3 scripts/archive_campaign.py --workers 8"
    python3 scripts/archive_campaign.py --cases c039_fourier_blob_16          # one case (test)

What goes where is defined in classify() and documented in docs/archive/campaign_v2_oak.md:
  <case>.tier1.tar  irreplaceable: stage-3 histograms (all blocks), station definitions, stage-3 surface dumps,
                    targets / CFD features / gates / noise, case and gas files, geometry, decks, logs, mesh records
  <case>.tier2.tar  expensive to regenerate:
                    - SPARTA restarts (stages 1, 2, 2b) and stage-3 grid dumps;
                    - the AERO-F mesh (sources/*.top), partitioned mesh (data/) and converged restart (references/);
                    - postpro/*.xpost reduced to the last (converged) time step, stored as postpro/<name>.laststep.xpost
  campaign.tar      ledger.json, gp/ (final models, predictions, fluxes), jobs/, figures/, excluded_stubs/
Skipped (regenerable or duplicate):
  - .exo and results/*.bin1;
  - the builder copy <case>/<case>/*.top, .msh, .msh1, *.dec*;
  - SPARTA stage 1-2b dumps;
  - xpost history before the last step.

Each tar is written straight to Oak while its MD5 is computed, then re-opened and checked member by member against
what was written. <dest>/MANIFEST.json collects, per tar, the MD5, size and member list. Finished, verified tars are
skipped on a rerun, so the job can simply be resubmitted.
"""

import argparse
import hashlib
import io
import json
import os
import re
import sys
import tarfile
import time
from multiprocessing import Pool

SRC = os.path.expandvars("$SCRATCH/air_campaign_v2")
DEST = os.path.expandvars("$OAK/kofib/DSMC-GPR/rarefied-surrogate/air_campaign_v2")


# ----------------------------------------------------------------------------------------------------------
# What goes where
# ----------------------------------------------------------------------------------------------------------
def classify(rel):
    """rel: path relative to the campaign root, e.g. 'sparta/<case>/out/stage3_00_thin/hist_N2.311000.bin'.
    Returns 'tier1', 'tier2', 'xpost' (tier 2, last step only) or None (skip)."""
    p = rel.split("/")
    name = p[-1]
    if p[0] == "sparta":
        if name.endswith(".restart"):
            return "tier2"
        if "stage3_00_thin" in p:
            return "tier2" if name.startswith("grid.") else "tier1"     # hist, surf dumps, stations, log -> tier 1
        if re.match(r"(grid|surf)\.\d+\.dump$", name):
            return None                                                 # stage 1-2b transient dumps
        return "tier1"                                                  # decks, case/gas files, .surf, logs, sizing
    if p[0] == "aerof":
        sub = p[2] if len(p) > 3 else ""
        if name.endswith(".exo") or "/results/" in rel and name.endswith(".bin1"):
            return None
        if "/postpro/" in rel and name.endswith(".xpost"):
            return "xpost"
        if "/references/" in rel or sub == "data":
            return "tier2"                                              # converged restart + its partitioned mesh
        if sub == "sources":
            return "tier2" if name.endswith(".top") else None           # the mesh; .top.dec partitions regenerable
        if len(p) > 3 and p[2] == p[1]:                                 # builder dir aerof/<case>/<case>/
            if re.search(r"(\.top|\.msh|\.msh1|\.dec\d*|\.top\.dec\.\d+)$", name) and not name.endswith("_struct.top") \
                    and not name.endswith("_struct_nd.top"):
                return None                                             # duplicates of sources/*.top or data/
            return "tier1"                                              # geo, curve, record, logs, png, struct files
        return "tier1"                                                  # targets, cfd_stations, gates, decks, logs
    return None


def last_xpost_step(path):
    """Header (2 lines) and the last time-step block (1 + n lines) of an ASCII xpost file, as bytes, read from the
    file's end; also the number of steps in the full file."""
    with open(path, "rb") as f:
        head = f.readline() + f.readline()
        n = int(head.split(b"\n")[1])
        f.seek(0, 2)
        end = f.tell()
        need, pos, buf = n + 1, end, b""
        while buf.count(b"\n") <= need and pos > 0:
            step = min(8 << 20, pos)
            pos -= step
            f.seek(pos)
            buf = f.read(step) + buf
        lines = buf.splitlines(keepends=True)
        block = b"".join(lines[-need:])
    steps = round((end - len(head)) / max(len(block), 1))
    if len(block.splitlines()) != need or len(block.splitlines()[0].split()) != 1:
        raise ValueError("unexpected xpost layout: %s" % path)
    return head + block, steps


# ----------------------------------------------------------------------------------------------------------
# Writing and verifying a tar
# ----------------------------------------------------------------------------------------------------------
class HashWriter:
    """File wrapper that computes the MD5 of everything written."""
    def __init__(self, f):
        self.f, self.md5, self.pos = f, hashlib.md5(), 0

    def write(self, b):
        self.md5.update(b)
        self.pos += len(b)
        return self.f.write(b)

    def tell(self):
        return self.pos

    def close(self):
        self.f.close()


def write_tar(path, members):
    """members: list of (arcname, source path, kind) with kind 'file' or 'xpost'. Returns the manifest entry."""
    tmp = path + ".partial"
    hw = HashWriter(open(tmp, "wb"))
    listing = []
    with tarfile.open(fileobj=hw, mode="w", format=tarfile.PAX_FORMAT) as tf:
        for arc, src, kind in members:
            if kind == "xpost":
                data, steps = last_xpost_step(src)
                arc = arc[:-len(".xpost")] + ".laststep.xpost"
                ti = tarfile.TarInfo(arc)
                ti.size, ti.mtime = len(data), int(os.path.getmtime(src))
                tf.addfile(ti, io.BytesIO(data))
                listing.append({"name": arc, "size": ti.size, "from": os.path.basename(src), "steps_in_source": steps})
            else:
                tf.add(src, arcname=arc, recursive=False)
                listing.append({"name": arc, "size": os.path.getsize(src)})
    hw.close()
    # verify: re-open the written file and compare every member's name and size
    with tarfile.open(tmp, "r") as tf:
        got = {m.name: m.size for m in tf.getmembers()}
    want = {m["name"]: m["size"] for m in listing}
    if got != want:
        raise RuntimeError("verification failed for %s (%d vs %d members)" % (path, len(got), len(want)))
    os.replace(tmp, path)
    return {"tar": os.path.basename(path), "bytes": os.path.getsize(path), "md5": hw.md5.hexdigest(),
            "n_members": len(listing), "verified": True, "members": listing}


def case_members(src, case):
    out = {"tier1": [], "tier2": []}
    for root in ("sparta", "aerof"):
        top = os.path.join(src, root, case)
        for d, _, files in os.walk(top):
            for f in sorted(files):
                full = os.path.join(d, f)
                rel = os.path.relpath(full, src)
                k = classify(rel)
                if k is None or os.path.islink(full):
                    continue
                out["tier2" if k in ("tier2", "xpost") else "tier1"].append((rel, full, "xpost" if k == "xpost" else "file"))
    return out


def do_case(args):
    src, dest, case = args
    t0, done = time.time(), []
    members = case_members(src, case)
    for tier in ("tier1", "tier2"):
        path = os.path.join(dest, "cases", "%s.%s.tar" % (case, tier))
        mpath = path + ".manifest.json"
        if os.path.exists(path) and os.path.exists(mpath):
            done.append(json.load(open(mpath)))
            continue
        if not members[tier]:
            continue
        entry = write_tar(path, members[tier])
        entry["case"], entry["tier"] = case, tier
        json.dump(entry, open(mpath, "w"), indent=1)
        done.append(entry)
    print("%-28s %s  (%.0f s)" % (case, "  ".join("%s %.2f GB" % (e["tier"], e["bytes"] / 1e9) for e in done),
                                  time.time() - t0), flush=True)
    return done


def do_campaign(src, dest):
    path = os.path.join(dest, "campaign.tar")
    mpath = path + ".manifest.json"
    if os.path.exists(path) and os.path.exists(mpath):
        return json.load(open(mpath))
    members = []
    for item in ("ledger.json", "gp", "jobs", "figures", "excluded_stubs"):
        full = os.path.join(src, item)
        if os.path.isfile(full):
            members.append((item, full, "file"))
        for d, _, files in os.walk(full):
            for f in sorted(files):
                members.append((os.path.relpath(os.path.join(d, f), src), os.path.join(d, f), "file"))
    entry = write_tar(path, members)
    entry["tier"] = "campaign"
    json.dump(entry, open(mpath, "w"), indent=1)
    return entry


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--dest", default=DEST)
    ap.add_argument("--cases", nargs="+", help="default: every case directory under sparta/ and aerof/")
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.dest, "cases"), exist_ok=True)
    cases = a.cases or sorted(set(os.listdir(os.path.join(a.src, "sparta"))) | set(os.listdir(os.path.join(a.src, "aerof"))))
    print("archiving %d cases from %s to %s with %d workers" % (len(cases), a.src, a.dest, a.workers), flush=True)
    entries = [do_campaign(a.src, a.dest)] if not a.cases else []
    with Pool(a.workers) as pool:
        for done in pool.imap_unordered(do_case, [(a.src, a.dest, c) for c in cases]):
            entries.extend(done)
    if not a.cases:                                   # full run: write the collected manifest
        man = {"source": a.src, "written": time.strftime("%Y-%m-%d %H:%M"), "n_tars": len(entries),
               "bytes": sum(e["bytes"] for e in entries),
               "tars": [{k: e[k] for k in ("tar", "bytes", "md5", "n_members", "verified")} for e in entries]}
        json.dump(man, open(os.path.join(a.dest, "MANIFEST.json"), "w"), indent=1)
        print("wrote MANIFEST.json: %d tars, %.1f GB" % (len(entries), man["bytes"] / 1e9))


if __name__ == "__main__":
    sys.exit(main())
