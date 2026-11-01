#!/usr/bin/env python3
"""Per-case driver: SPARTA + AERO-F + targets + gates for manifest cases, as a chain of Slurm jobs.

    python3 scripts/run_case.py --manifest M.csv --root ROOT --cases c1 [c2 ...] [--after JOBID] [--dry-run]

Runs on a login node: it only writes job scripts and submits them with dependencies (no polling).
Per case, under ROOT/jobs/<case>/:
  prep     1 task, 8 cpus   SPARTA stub (written here, before submission) is already in place; builds the
                            AERO-F case with 240 partitions (scripts/build_aerof_case.py --nparts 240)
  aerof    10 nodes x 24    AERO-F steps 1 + 2 (recipe decks) on 240 ranks              afterany:prep
  dsmc     10 nodes x 24    scripts/dsmc_chain.sh: SPARTA stages 1, 2, (2b), 3 on 240     afterany:aerof
  post     1 task           AERO-F postpro (merge at full precision, ppwall, xp2exo)      afterany:aerof
  targets  1 task, 4 cpus   case_targets (--ch total), plot_stations, rot_check, case_gates -> ledger
                                                                                          afterany:dsmc:post
Dependencies are afterany: a failed stage never strands its dependents; every job checks its inputs, and
the gates (always run last) record pass / fail per case in the ledger.
All 240-rank jobs (aerof, dsmc) are on 10 whole cfarhat nodes and run one at a time: within a case dsmc
waits for aerof, and with several --cases (or --after JOBID) each case's aerof waits for the previous
case's dsmc (afterany), so the 240-rank jobs form one sequential chain. The ledger ROOT/ledger.json
records the submitted job ids and, after the targets job, the gate results (scripts/case_gates.py).
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, HERE)

NODES, PER_NODE = 10, 24
RANKS = NODES * PER_NODE
PARTITION = "cfarhat"
SET = "stage3_00_thin"
AEROF = "/home/groups/cfarhat/bin/aerof2"
AEROF_MODULES = "ml devel math; ml gcc/9.1.0 openmpi/4.0.3 imkl/2019"


def job(path, name, log, time_, body, nodes=None, ntasks=1, cpus=1):
    hdr = ["#!/bin/bash", "#SBATCH -J %s" % name, "#SBATCH -p %s" % PARTITION, "#SBATCH --time=%s" % time_,
           "#SBATCH -o %s" % log]
    if nodes:
        hdr += ["#SBATCH --nodes=%d" % nodes, "#SBATCH --ntasks-per-node=%d" % PER_NODE]
    else:
        hdr += ["#SBATCH --ntasks=%d" % ntasks, "#SBATCH --cpus-per-task=%d" % cpus]
    with open(path, "w") as f:
        f.write("\n".join(hdr) + "\n\nset -u\n" + body)
    os.chmod(path, 0o755)
    return path


def submit(path, deps, dry):
    cmd = ["sbatch", "--parsable"] + (["--dependency=" + ",".join(deps)] if deps else []) + [path]
    if dry:
        print("    [dry-run]", " ".join(cmd))
        return "DRY%d" % (abs(hash(path)) % 100000)
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.strip().split(";")[0]


def ledger_update(path, case, entry):
    from case_gates import update_ledger
    update_ledger(path, case, entry)


def one_case(row, a, after):
    from build_aerof_case import sparta_stub
    case = row["case"]
    root = os.path.abspath(a.root)
    S = sparta_stub(row, os.path.join(root, "sparta"))                    # light: surf, decks, case.json
    R = os.path.join(root, "aerof", case)
    J = os.path.join(root, "jobs", case)
    os.makedirs(J, exist_ok=True)
    env = "cd %s && source env.sh >/dev/null 2>&1\n" % REPO
    led = os.path.join(root, "ledger.json")

    prep = job(os.path.join(J, "prep.sbatch"), case[:20] + "-prep", os.path.join(J, "prep.%j.out"), a.time_prep,
               env + "python3 scripts/build_aerof_case.py %s --root %s --nparts %d --time %s\n"
               % (S, os.path.join(root, "aerof"), RANKS, a.time_aerof), cpus=8)
    aer = job(os.path.join(J, "aerof.sbatch"), case[:20] + "-aerof", os.path.join(J, "aerof.%j.out"), a.time_aerof,
              """[ -f %(R)s/case.json ] || { echo "no AERO-F case (prep failed)"; exit 21; }
cd %(R)s
ml purge >/dev/null 2>&1; %(mods)s
for step in 1 2; do
  deck=FluidFileABL; [ $step = 2 ] && deck=FluidFileABL2
  t0=$(date +%%s)
  mpirun -np %(np)d %(aerof)s simulations/%(c)s/$deck > simulations/%(c)s/log_step$step.out 2>&1; e=$?
  echo "$(date +%%F_%%T) step $step exit=$e $(( $(date +%%s) - t0 )) s; $(grep -E '^It ' simulations/%(c)s/log_step$step.out | tail -1 | cut -c1-70)"
  [ $e = 0 ] || exit $e
done
""" % {"R": R, "mods": AEROF_MODULES, "np": RANKS, "aerof": AEROF, "c": case}, nodes=NODES)
    dsmc = job(os.path.join(J, "dsmc.sbatch"), case[:20] + "-dsmc", os.path.join(J, "dsmc.%j.out"), a.time_dsmc,
               "bash %s/scripts/dsmc_chain.sh %s %d\n" % (REPO, S, RANKS), nodes=NODES)
    post = job(os.path.join(J, "post.sbatch"), case[:20] + "-post", os.path.join(J, "post.%j.out"), a.time_post,
               "[ -f %s/postpro.sh ] || { echo 'no AERO-F case'; exit 31; }\nbash %s/postpro.sh\n" % (R, R))
    tgt = job(os.path.join(J, "targets.sbatch"), case[:20] + "-targets", os.path.join(J, "targets.%j.out"),
              a.time_targets, env + """# each step may fail (a missing stage); the gates always run and record the outcome
python3 scripts/case_targets.py %(S)s %(R)s --set %(set)s --ch total || echo "case_targets failed"
python3 scripts/plot_stations.py %(S)s --set %(set)s || echo "plot_stations failed"
python3 scripts/rot_check.py --sparta %(S)s --aerof %(R)s --set %(set)s > %(R)s/rot_check.txt || echo "rot_check failed"
python3 scripts/case_gates.py %(S)s %(R)s --set %(set)s --ledger %(led)s
""" % {"S": S, "R": R, "set": SET, "led": led}, cpus=4)

    print("%s:" % case)
    j_prep = submit(prep, [], a.dry_run)
    # afterany throughout: a failed stage never leaves dependents pending forever; each job checks its
    # inputs and the targets job's gates record the failure in the ledger
    j_aer = submit(aer, ["afterany:" + j_prep + ((":" + after) if after else "")], a.dry_run)
    j_dsmc = submit(dsmc, ["afterany:" + j_aer], a.dry_run)
    j_post = submit(post, ["afterany:" + j_aer], a.dry_run)
    j_tgt = submit(tgt, ["afterany:%s:%s" % (j_dsmc, j_post)], a.dry_run)
    ids = {"prep": j_prep, "aerof": j_aer, "dsmc": j_dsmc, "post": j_post, "targets": j_tgt}
    print("    jobs " + "  ".join("%s %s" % kv for kv in ids.items()))
    if not a.dry_run:
        ledger_update(led, case, {"status": "submitted", "submitted": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                  "jobs": ids, "ranks": RANKS, "set": SET, "sparta": S, "aerof": R,
                                  "manifest": os.path.abspath(a.manifest)})
    return j_dsmc


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--cases", nargs="+", required=True)
    ap.add_argument("--after", default=None, help="job id the first case's 240-rank chain waits for (afterany)")
    ap.add_argument("--dry-run", action="store_true", help="write the job scripts, print the sbatch commands")
    ap.add_argument("--time-prep", default="01:00:00")
    ap.add_argument("--time-aerof", default="04:00:00")
    ap.add_argument("--time-dsmc", default="24:00:00")
    ap.add_argument("--time-post", default="01:00:00")
    ap.add_argument("--time-targets", default="02:00:00")
    a = ap.parse_args()
    rows = {r["case"]: r for r in csv.DictReader(open(a.manifest))}
    missing = [c for c in a.cases if c not in rows]
    if missing:
        raise SystemExit("not in %s: %s" % (a.manifest, missing))
    after = a.after
    for c in a.cases:
        after = one_case(rows[c], a, after)
    print("last 240-rank job: %s (pass as --after to chain further cases)" % after)


if __name__ == "__main__":
    main()
