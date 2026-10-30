#!/bin/bash
# Run a solver-setting variant of a prepared case, reusing its mesh.
#
# WHY THIS EXISTS: a Mach-10 blunt-body start is prone to negative pressure in
# the near-wall cells before the bow shock forms -- the whole field begins as
# uniform freestream and the no-slip isothermal wall is imposed instantaneously,
# so second-order reconstruction extrapolates through a discontinuity that is
# still one cell wide. The handoff (section 5) anticipates needing to tune the
# upwinding (Beta) and dissipation (Gamma) and to iterate. This script makes
# each attempt cheap: the mesh, sower output and everything else are shared by
# symlink, so only the FluidFile differs.
#
# SOLVER SETTINGS ARE THE USER'S CALL, not the pipeline's. This script does not
# choose them; it runs what you pass. For reference the available fluxes are
# Roe, VanLeer, HLLE, HLLC, RotatedRiemann (IoDataCore.C:3313) -- AERO-F has no
# AUSM.
#
# Usage:
#   BASE=$SCRATCH/argon_cylinder_kn0p002 SIM=argon_cylinder_kn0p002 \
#     ./scripts/run_aerof_variant.sh <name> [sed-expression ...]
#
# Examples (illustrative only -- not recommendations):
#   ./scripts/run_aerof_variant.sh cfl01   's/Cfl0 = 1;/Cfl0 = 0.1;/'
#   ./scripts/run_aerof_variant.sh order1  's/Reconstruction = Linear;/Reconstruction = Constant;/'
#   ./scripts/run_aerof_variant.sh failsafe 's/FailSafe = Off;/FailSafe = On;/'

set -uo pipefail

NAME=$1; shift
BASE=${BASE:?set BASE to a prepared case root}
SIM=${SIM:-Case2}
NP=${NP:-4}
DST=$BASE-var-$NAME

mkdir -p "$DST/simulations/$SIM"/{results,references,postpro}
# sources/ and data/ are identical for every variant: only the FluidFile
# changes, so link rather than copy (the argon data/ is ~12 MB per case).
for d in sources data; do
  [ -e "$DST/$d" ] || ln -s "$BASE/$d" "$DST/$d"
done

cp "$BASE/simulations/$SIM/FluidFile" "$DST/simulations/$SIM/FluidFile"
for expr in "$@"; do
  sed -i "$expr" "$DST/simulations/$SIM/FluidFile"
done

ml purge >/dev/null 2>&1
ml devel math >/dev/null 2>&1
ml gcc/9.1.0 openmpi/4.0.3 imkl/2019 >/dev/null 2>&1

cd "$DST"
start=$(date +%s)
timeout "${TIMEOUT:-3600}" mpirun -np "$NP" /home/groups/cfarhat/bin/aerof2 \
  "simulations/$SIM/FluidFile" > "simulations/$SIM/log.out" 2>&1
rc=$?
wall=$(( $(date +%s) - start ))

log="simulations/$SIM/log.out"
its=$(grep -c '^It ' "$log")
last=$(grep '^It ' "$log" | tail -1)
negp=$(grep -c 'negative pressure' "$log")

printf '%-14s rc=%-3s %5ss  its=%-6s neg_p=%-7s %s\n' \
  "$NAME" "$rc" "$wall" "$its" "$negp" "$last"
