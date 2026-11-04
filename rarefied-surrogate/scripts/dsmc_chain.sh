#!/bin/bash
# SPARTA stages 1 -> 2 -> (2b refill) -> 3 for one case, inside an allocation of NP ranks.
#   dsmc_chain.sh <sparta_case_dir> [NP]          (default NP = $SLURM_NTASKS, else 240)
# Station set: stage3_00_thin = delta max(min(0.25 lambda_wall, 0.01 L), 0), stage-3 dt = delta_min / (3 c_bar_w)
# (L20), curvature limit delta <= 0.2 / kappa (L24/L27), per-species histograms (M18) with the rotational
# moments for gases with rotation (L21), sampling min(budget, 300k) steps (L27), extended up to 2M steps when
# the curvature-limited stations ask for more (Cp, L28), in 10 batch-means blocks (noise, L28). Each stage runs only
# if the previous one exited 0; a stage whose output already
# exists is skipped (rerun after a failure resumes). Exit status = first failing stage's.
set -u
D=$(readlink -f "$1"); NP=${2:-${SLURM_NTASKS:-240}}
REPO=$(readlink -f "$(dirname "$0")/..")
SPA=$HOME/sparta-20Jan2025/src/spa_mpi
SET=stage3_00_thin
py() { ( cd "$REPO" && source env.sh >/dev/null 2>&1 && python3 "$@" ); }
spa() { ( ml purge >/dev/null 2>&1; ml openmpi/4.1.2 libpng; cd "$D"; t0=$(date +%s)
          mpirun -np "$NP" "$SPA" -in "$1" > /dev/null 2> "${1#in.}.err"; e=$?
          echo "$(date +%F_%T) $1 np=$NP exit=$e $(( $(date +%s) - t0 )) s"; exit $e ); }
S3="scripts/stage3_decks.py $D --row-json case.json --c 0.25 --cap-L 0.01 --repeats 1 --tag _thin --max-sample 300000 --kappa-c 0.2 --kappa-max-sample 2000000 --n-blocks 10"
echo "=== $(basename "$D") on $NP ranks, $(date)"
[ -f "$D/out/stage1.restart" ] || spa in.stage1 || exit 11
[ -f "$D/in.stage2" ] || py scripts/stage2_decks.py "$D" || exit 12
[ -f "$D/out/stage2/stage2.restart" ] || spa in.stage2 || exit 13
if [ ! -f "$D/in.$SET" ]; then
  py $S3 --refill || exit 14
  if [ -f "$D/in.stage2b" ] && [ ! -f "$D/out/stage2b/stage2b.restart" ]; then
    spa in.stage2b || exit 15
    py $S3 || exit 16
  fi
fi
[ -f "$D/in.$SET" ] || { echo "no in.$SET written"; exit 17; }
ls "$D/out/$SET"/hist*.bin >/dev/null 2>&1 || spa in.$SET || exit 18
ls -la "$D/out/$SET"/hist*.bin
echo "=== done $(date)"
