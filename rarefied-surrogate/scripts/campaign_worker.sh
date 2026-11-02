#!/bin/bash
# Run a list of cases back to back inside ONE allocation (scripts/run_campaign.py writes the job).
#   campaign_worker.sh <root> <case_list_file> [NP]
# Per case: scripts/case_pipeline.sh (AERO-F build, AERO-F and SPARTA on NP ranks, postpro), then
# scripts/case_finish.sh (targets, gates) in the background while the next case starts. Every stage
# is skipped if already done, so resubmitting the same job after a time-out resumes where it stopped.
set -u
ROOT=$(readlink -f "$1"); LIST=$2; NP=${3:-${SLURM_NTASKS:-240}}
REPO=$(readlink -f "$(dirname "$0")/..")
echo "=== campaign worker: $(grep -cv '^\s*\(#\|$\)' "$LIST") cases on $NP ranks, job ${SLURM_JOB_ID:-none}, $(date)"
# read the whole list first: mpirun inside the pipeline reads stdin, so a `while read` loop over the
# file would lose every case after the first (job 50811405 ran only v05)
mapfile -t CASES < <(grep -v '^\s*\(#\|$\)' "$LIST")
for C in "${CASES[@]}"; do
  if [ -f "$ROOT/aerof/$C/gates.json" ] && [ -f "$ROOT/aerof/$C/aerof_done" ]; then
    echo "$(date +%F_%T) [$C] already finished (gates.json present), skipped"; continue
  fi
  echo "$(date +%F_%T) [$C] start"
  bash "$REPO/scripts/case_pipeline.sh" "$ROOT" "$C" "$NP" < /dev/null; e=$?
  echo "$(date +%F_%T) [$C] pipeline exit=$e"
  bash "$REPO/scripts/case_finish.sh" "$ROOT" "$C" < /dev/null &
done
wait
echo "=== campaign worker done $(date)"
