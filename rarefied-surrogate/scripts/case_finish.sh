#!/bin/bash
# Serial post-DSMC work for one case (targets, station figure, rotational check, gates -> ledger).
#   case_finish.sh <root> <case>        run by scripts/campaign_worker.sh in the background
set -u
ROOT=$(readlink -f "$1"); C=$2
REPO=$(readlink -f "$(dirname "$0")/..")
S=$ROOT/sparta/$C; R=$ROOT/aerof/$C; J=$ROOT/jobs/$C; SET=stage3_00_thin
cd "$REPO" && source env.sh >/dev/null 2>&1
{ python3 scripts/case_targets.py "$S" "$R" --set $SET --ch total || echo "case_targets failed"
  python3 scripts/plot_stations.py "$S" --set $SET || echo "plot_stations failed"
  # per-station target noise variances from the batch-means blocks (targets_noise.json, L28): BEFORE the
  # rotational check and the gates, which use them (noise-aware gates, L29)
  python3 scripts/block_noise.py "$S" "$R" --set $SET 2>/dev/null || echo "block_noise failed"
  python3 scripts/rot_check.py --sparta "$S" --aerof "$R" --set $SET > "$R/rot_check.txt" || echo "rot_check failed"
  python3 scripts/case_gates.py "$S" "$R" --set $SET --ledger "$ROOT/ledger.json"
} > "$J/targets.log" 2>&1
echo "$(date +%F_%T) [$C] gates: $(grep -m1 -E ': (PASS|FAIL)' "$J/targets.log")"
