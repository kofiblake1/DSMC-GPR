#!/usr/bin/env python3
"""All cases in ONE allocation: 10 cfarhat nodes x 24 = 240 ranks, cases run back to back.

    python3 scripts/run_campaign.py --manifest M.csv --root ROOT [--cases c1 c2 ...] [--time 7-00:00:00]
                                    [--name NAME] [--dry-run]

On the login node (light): writes each case's SPARTA stub (surface, stage-1 deck, case.json) under
ROOT/sparta, the case list ROOT/jobs/<NAME>.cases (manifest order unless --cases is given) and the job
ROOT/jobs/<NAME>.sbatch, then submits it (unless --dry-run). Inside the job,
scripts/campaign_worker.sh runs, per case:
  scripts/case_pipeline.sh  AERO-F build (240 partitions) -> AERO-F steps 1 + 2 on 240 ranks
                            -> SPARTA stages 1, 2, (2b), 3 on 240 ranks (postpro in the background)
  scripts/case_finish.sh    targets, station figure, rotational check, gates -> ROOT/ledger.json
                            (in the background, while the next case runs)
Every stage is skipped when its output exists: if the job times out, rerun this command (or resubmit
the .sbatch) and it resumes. Per-case logs: ROOT/jobs/<case>/; the worker log: ROOT/jobs/<NAME>.<jobid>.out.
"""

import argparse
import csv
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, HERE)

NODES, PER_NODE, PARTITION = 10, 24, "cfarhat"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--cases", nargs="+", default=None, help="subset / order (default: every manifest row)")
    ap.add_argument("--time", default="7-00:00:00", help="time limit of the single job (cfarhat maximum 7 days; resubmit to resume)")
    ap.add_argument("--name", default="campaign")
    ap.add_argument("--exclude-file", default=None,
                    help="cases to skip, one per line (# comments); default <manifest dir>/excluded_cases.txt if present")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    from build_aerof_case import sparta_stub
    from case_gates import update_ledger
    rows = {r["case"]: r for r in csv.DictReader(open(a.manifest))}
    ex = a.exclude_file or os.path.join(os.path.dirname(os.path.abspath(a.manifest)), "excluded_cases.txt")
    excluded = ({l.split()[0] for l in open(ex) if l.strip() and not l.startswith("#")}
                if os.path.exists(ex) else set())
    cases = [c for c in (a.cases or list(rows)) if c not in excluded]
    if excluded:
        print("excluded (%s): %s" % (ex, " ".join(sorted(excluded))))
    missing = [c for c in cases if c not in rows]
    if missing:
        raise SystemExit("not in %s: %s" % (a.manifest, missing))
    root = os.path.abspath(a.root)
    jobs = os.path.join(root, "jobs")
    os.makedirs(jobs, exist_ok=True)
    for c in cases:
        sparta_stub(rows[c], os.path.join(root, "sparta"))
    lst = os.path.join(jobs, a.name + ".cases")
    with open(lst, "w") as f:
        f.write("# %s, %s\n" % (os.path.abspath(a.manifest), time.strftime("%Y-%m-%dT%H:%M:%S")))
        f.write("\n".join(cases) + "\n")
    sb = os.path.join(jobs, a.name + ".sbatch")
    with open(sb, "w") as f:
        f.write("""#!/bin/bash
#SBATCH -J %(name)s
#SBATCH -p %(part)s
#SBATCH --nodes=%(nodes)d
#SBATCH --ntasks-per-node=%(per)d
#SBATCH --time=%(time)s
#SBATCH -o %(jobs)s/%(name)s.%%j.out
# %(n)d cases back to back on %(np)d ranks (scripts/run_campaign.py); resubmit to resume after a time-out
bash %(repo)s/scripts/campaign_worker.sh %(root)s %(lst)s %(np)d
""" % {"name": a.name, "part": PARTITION, "nodes": NODES, "per": PER_NODE, "time": a.time, "jobs": jobs,
       "n": len(cases), "np": NODES * PER_NODE, "repo": REPO, "root": root, "lst": lst})
    os.chmod(sb, 0o755)
    print("%d cases -> %s\n  %s\n  job %s (%d nodes x %d, %s, time %s)" % (
        len(cases), lst, " ".join(cases), sb, NODES, PER_NODE, PARTITION, a.time))
    if a.dry_run:
        print("  [dry-run] sbatch %s" % sb)
        return
    jid = subprocess.run(["sbatch", "--parsable", sb], check=True, capture_output=True, text=True).stdout.strip()
    led = os.path.join(root, "ledger.json")
    for c in cases:
        update_ledger(led, c, {"status": "queued", "campaign_job": jid, "campaign": a.name,
                               "queued": time.strftime("%Y-%m-%dT%H:%M:%S")})
    print("  submitted job %s" % jid)


if __name__ == "__main__":
    main()
