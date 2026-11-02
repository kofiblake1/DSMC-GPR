#!/bin/bash
# One case's full pipeline INSIDE an allocation (used by scripts/campaign_worker.sh):
#   case_pipeline.sh <root> <case> [NP]
#   1. AERO-F build (240 partitions)             -> root/aerof/<case>/          skipped if case.json exists
#   2. AERO-F steps 1 + 2 on NP ranks            (marker aerof_done)            skipped if done
#   3. AERO-F postpro, IN THE BACKGROUND (serial) while ...
#   4. SPARTA stages 1 -> 2 -> (2b) -> 3 on NP   (scripts/dsmc_chain.sh, resumable)
#   then waits for the postpro; the worker runs scripts/case_finish.sh (targets, gates) in the background
#   so the next case's 240-rank work starts immediately
# Exit status: nonzero if a 240-rank stage failed (the worker logs it and moves on).
set -u
ROOT=$(readlink -f "$1"); C=$2; NP=${3:-${SLURM_NTASKS:-240}}
REPO=$(readlink -f "$(dirname "$0")/..")
S=$ROOT/sparta/$C; R=$ROOT/aerof/$C; J=$ROOT/jobs/$C; LED=$ROOT/ledger.json; SET=stage3_00_thin
AEROF=/home/groups/cfarhat/bin/aerof2
mkdir -p "$J"
py() { ( cd "$REPO" && source env.sh >/dev/null 2>&1 && python3 "$@" ); }
ledger() { py -c "import sys; sys.path.insert(0,'scripts'); from case_gates import update_ledger; import time
update_ledger('$LED', '$C', {'status': '$1', 'updated': time.strftime('%Y-%m-%dT%H:%M:%S'), 'job': '${SLURM_JOB_ID:-}'})"; }
log() { echo "$(date +%F_%T) [$C] $*"; }

ledger running
# 1. build
if [ ! -f "$R/case.json" ]; then
  py scripts/build_aerof_case.py "$S" --root "$ROOT/aerof" --nparts "$NP" > "$J/build.log" 2>&1 \
    || { log "AERO-F build failed (see $J/build.log)"; ledger build_failed; exit 21; }
  log "AERO-F built: $(tail -1 "$J/build.log" | cut -c1-120)"
fi
# 2. AERO-F
if [ ! -f "$R/aerof_done" ]; then
  ( cd "$R"; ml purge >/dev/null 2>&1; ml devel math; ml gcc/9.1.0 openmpi/4.0.3 imkl/2019
    for step in 1 2; do
      deck=FluidFileABL; [ $step = 2 ] && deck=FluidFileABL2
      t0=$(date +%s)
      mpirun -np "$NP" $AEROF simulations/$C/$deck > simulations/$C/log_step$step.out 2>&1; e=$?
      echo "$(date +%F_%T) [$C] AERO-F step $step exit=$e $(( $(date +%s) - t0 )) s; $(grep -E '^It ' simulations/$C/log_step$step.out | tail -1 | cut -c1-60)"
      [ $e = 0 ] || exit $e
    done ) && touch "$R/aerof_done" || { log "AERO-F failed"; ledger aerof_failed; }
fi
# 3. postpro in the background
PP=""
if [ -f "$R/aerof_done" ] && [ ! -f "$R/simulations/$C/$C.exo" ]; then
  bash "$R/postpro.sh" > "$J/post.log" 2>&1 &
  PP=$!
fi
# 4. DSMC
bash "$REPO/scripts/dsmc_chain.sh" "$S" "$NP" > "$J/dsmc.log" 2>&1; DS=$?
log "DSMC chain exit=$DS ($(grep -c 'exit=0' "$J/dsmc.log") stage runs ok; see $J/dsmc.log)"
# postpro (started before the DSMC chain) is normally long done by now
[ -n "$PP" ] && { wait $PP; log "AERO-F postpro exit=$? ($J/post.log)"; }
[ -f "$R/aerof_done" ] && [ $DS = 0 ]
