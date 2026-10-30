#!/bin/bash
# Wrapper that runs AERO-S in its own module environment, isolated from the
# python stack (the binary needs openblas/openmpi, cf. run_beam.sh).
#
# Usage:  aeros_env.sh -t deck.aeros        (writes <CONTROL name>.top)

AEROS=${AEROS:-/home/users/kofib/aero-s/bin/aeros}

ml purge >/dev/null 2>&1
ml gcc openmpi openblas >/dev/null 2>&1
exec mpirun -np 1 "$AEROS" "$@"
