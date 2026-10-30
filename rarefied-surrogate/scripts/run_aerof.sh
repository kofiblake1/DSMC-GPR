#!/bin/bash
# Run AERO-F on a prepared case root.
#
# Usage:
#   ./scripts/run_aerof.sh <case_root> [nprocs]
#   SIM=<name> ./scripts/run_aerof.sh <case_root> [nprocs]
#
# SIM names the simulations/<SIM>/ subdirectory. If omitted it is AUTO-DETECTED
# when the case root contains exactly one, which is the usual situation.
#
# Note that `SIM=x` on its own line does NOT reach this script -- a bare
# assignment sets a shell variable, not an exported one, and the script runs in
# a child process. Put it on the SAME line as the command (or export it):
#     SIM=argon_cylinder_kn0p002 ./scripts/run_aerof.sh $SCRATCH/rs_argon_run
#
# Three deviations/traps around the module environment, all forced:
#   * cmake/3.8.1 is gone from Sherlock (only 3.11.1+ remain) and Lmod aborts
#     the whole `module load` if any member is missing, so the tutorial's module
#     line silently loads nothing. cmake is build-time only and is dropped.
#   * the module category must be loaded in its own `ml` call first, otherwise
#     `ml <category> <module>` silently loads nothing on this cluster.
#   * never pipe `ml` into another command: it is a shell function that evals
#     its output, and a pipe puts it in a subshell, so the change is lost.

set -euo pipefail

usage() {
  echo "usage: $0 <case_root> [nprocs]        (SIM=<name> optional)" >&2
  echo >&2
  echo "prepared case roots under \$SCRATCH:" >&2
  for d in "$SCRATCH"/*/simulations; do
    [ -d "$d" ] || continue
    r=$(dirname "$d")
    printf '  %-46s sims: %s\n' "$r" "$(ls "$d" 2>/dev/null | tr '\n' ' ')" >&2
  done
  exit 2
}

# A case root is required. Defaulting to one silently runs the wrong case and
# still reports success, which is worse than failing.
[ $# -ge 1 ] || usage
ROOT=$1
NP=${2:-4}
AEROF=/home/groups/cfarhat/bin/aerof2

[ -d "$ROOT" ] || { echo "no such case root: $ROOT" >&2; usage; }
[ -d "$ROOT/simulations" ] || {
  echo "$ROOT has no simulations/ -- run prep_aerof_case.sh first" >&2; exit 2; }

# Resolve SIM: explicit, else auto-detect a lone subdirectory.
if [ -n "${SIM:-}" ]; then
  :
else
  mapfile -t _sims < <(cd "$ROOT/simulations" && ls -d */ 2>/dev/null | tr -d /)
  if [ ${#_sims[@]} -eq 1 ]; then
    SIM=${_sims[0]}
    echo "SIM not set; auto-detected the only simulation: $SIM"
  else
    echo "SIM is not set and $ROOT/simulations holds ${#_sims[@]} entries:" >&2
    printf '  %s\n' "${_sims[@]}" >&2
    echo "Re-run with SIM=<name> on the SAME line as the command." >&2
    exit 2
  fi
fi

FLUID=$ROOT/simulations/$SIM/FluidFileABL
[ -f "$FLUID" ] || {
  echo "no FluidFile at $FLUID" >&2; exit 2; }

ml purge >/dev/null 2>&1
ml devel math >/dev/null 2>&1
ml gcc/9.1.0 openmpi/4.0.3 imkl/2019 >/dev/null 2>&1

cd "$ROOT"
TOP=$(ls sources/*.top 2>/dev/null | head -1)
mkdir -p "simulations/$SIM/results" "simulations/$SIM/references"

# Echo the resolved inputs, so a wrong case is obvious before the solve starts
# rather than after.
echo "root     $ROOT"
echo "sim      $SIM"
echo "deck     simulations/$SIM/FluidFile"
echo "mesh     ${TOP:-<none>}  ($(grep -c . "${TOP:-/dev/null}" 2>/dev/null || echo 0) lines)"
echo "ranks    $NP"
echo "log      $ROOT/simulations/$SIM/log.out"
echo

time mpirun -np "$NP" "$AEROF" "simulations/$SIM/FluidFileABL" \
  > "simulations/$SIM/log.out" 2>&1 || true

echo
LOG=simulations/$SIM/log.out
printf 'iterations reached : %s\n' "$(grep -c '^It ' "$LOG" || true)"
printf 'negative pressure  : %s node reports\n' "$(grep -c 'negative pressure' "$LOG" || true)"
grep '^It ' "$LOG" | head -1 || true
grep '^It ' "$LOG" | tail -1 || true
if [ -f "simulations/$SIM/results/Residual.out" ]; then
  echo
  tail -3 "simulations/$SIM/results/Residual.out"
fi
