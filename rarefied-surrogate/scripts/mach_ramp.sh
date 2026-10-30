#!/bin/bash
# Mach continuation: reach a high-Mach solution by restarting through a ladder
# of intermediate Mach numbers.
#
# WHY. A cold start at M=10 dies at iteration 0. The whole field begins as
# uniform freestream, and the first cell (dn = 9.33e-6 m) must span
# 2634 m/s -> 0 and 200 K -> 500 K; second-order reconstruction across that
# produces negative pressure immediately. Measured on this case:
#
#   cold start, M=10                 -> 2407 bad nodes at iteration 0
#   cold start, M=10, FailSafe=On    -> 2407 bad nodes (failsafe never engages:
#                                       this is the initial evaluation, before
#                                       any step is taken)
#   restart from converged M=1.5     -> 4 bad nodes after 9 iterations
#
# So the restart is the right mechanism and the Mach STEP is what has to
# shrink. Each rung starts from the previous rung's converged field, where the
# wall boundary layer already exists.
#
# This is a procedure, not a physics choice: it changes only Mach and the
# restart pointers. Beta, Gamma, flux, limiter, CFL law and the preconditioner
# are whatever the base deck carries.
#
# TWO GOTCHAS, both learned the hard way:
#   * Restart.data carries the ITERATION COUNTER. Restarting a run that ended
#     at iteration 1000 with MaxIts = 1000 exits immediately having done
#     nothing. MaxIts must be budgeted past the inherited count; this script
#     reads the counter and adds to it.
#   * AERO-F appends the cluster suffix, so give "Solution.bin" and it reads
#     Solution.bin1 -- same convention as GeometryPrefix.
#
# Usage:
#   BASE=$SCRATCH/rs_argon_run SIM=argon_cylinder_kn0p002 \
#     ./scripts/mach_ramp.sh "3 5 7 10" [its_per_rung]
#
# BASE must already hold a CONVERGED solution in
# simulations/$SIM/references/ (Solution.bin1 + Restart.data).

set -uo pipefail

LADDER=${1:?give a Mach ladder, e.g. "3 5 7 10"}
STEP_ITS=${2:-300}
BASE=${BASE:?set BASE to a converged case root}
SIM=${SIM:-Case2}
NP=${NP:-4}
AEROF=/home/groups/cfarhat/bin/aerof2

ml purge >/dev/null 2>&1
ml devel math >/dev/null 2>&1
ml gcc/9.1.0 openmpi/4.0.3 imkl/2019 >/dev/null 2>&1

src_refs=$BASE/simulations/$SIM/references
[ -f "$src_refs/Solution.bin1" ] || {
  echo "no converged solution at $src_refs/Solution.bin1" >&2; exit 2; }

printf '%-8s %-7s %6s %7s %-14s %s\n' rung mach its neg_p residual verdict

prev_refs=$src_refs
for M in $LADDER; do
  tag=$(echo "$M" | tr -d .)
  DST=$BASE-ramp-m$tag
  mkdir -p "$DST"/simulations/$SIM/{results,references,postpro} "$DST"/restart_src
  for d in sources data; do
    [ -e "$DST/$d" ] || ln -s "$BASE/$d" "$DST/$d"
  done
  cp "$prev_refs"/Solution.bin1 "$prev_refs"/Restart.data "$DST/restart_src/"

  # Budget iterations past the inherited counter.
  inherited=$(grep -oP 'Iteration\s*=\s*\K[0-9]+' "$DST/restart_src/Restart.data" \
              || echo 0)
  budget=$(( inherited + STEP_ITS ))

  python3 - "$BASE/simulations/$SIM/FluidFile" \
           "$DST/simulations/$SIM/FluidFile" "$M" "$budget" <<'PY'
import re, sys
src, dst, mach, budget = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
s = open(src).read()
s = re.sub(r'(under Inlet \{.*?)\bMach\s*=\s*[-\d.eE+]+\s*;',
           r'\1Mach = %s;' % mach, s, flags=re.S)
s = re.sub(r'^(\s*)MaxIts = \d+;', r'\g<1>MaxIts = %s;' % budget, s,
           count=1, flags=re.M)
if 'Solution = "restart_src' not in s:
    s = s.replace('  GeometryPrefix = "data/fluidmodel";',
                  '  GeometryPrefix = "data/fluidmodel";\n'
                  '  Solution = "restart_src/Solution.bin";\n'
                  '  RestartData = "restart_src/Restart.data";')
if 'Mach = "Mach.bin"' not in s:
    s = s.replace('    Pressure = "Pressure.bin";',
                  '    Pressure = "Pressure.bin";\n    Mach = "Mach.bin";')
open(dst, 'w').write(s)
PY

  ( cd "$DST" && timeout "${TIMEOUT:-3600}" mpirun -np "$NP" "$AEROF" \
      "simulations/$SIM/FluidFile" > "simulations/$SIM/log.out" 2>&1 )
  log=$DST/simulations/$SIM/log.out
  its=$(grep -c '^It ' "$log")
  negp=$(grep -c 'negative pressure' "$log")
  res=$(grep '^It ' "$log" | tail -1 | grep -oP 'Res = \K[\d.e+-]+')

  if [ "$negp" -gt 0 ] || [ -z "${res:-}" ]; then
    printf '%-8s %-7s %6s %7s %-14s %s\n' "m$tag" "$M" "$its" "$negp" \
      "${res:-n/a}" "FAILED -- shrink the step before this rung"
    exit 1
  fi
  printf '%-8s %-7s %6s %7s %-14s %s\n' "m$tag" "$M" "$its" "$negp" "$res" ok
  prev_refs=$DST/simulations/$SIM/references
done

echo
echo "ladder complete; final solution in $prev_refs"
