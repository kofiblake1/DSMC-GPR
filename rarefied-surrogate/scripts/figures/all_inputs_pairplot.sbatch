#!/bin/bash
#SBATCH --job-name=fig_all_inputs
#SBATCH -p cfarhat
#SBATCH -N 1
#SBATCH -c 2
#SBATCH --mem=16G
#SBATCH -t 01:00:00
#SBATCH -o /scratch/users/kofib/figure_jobs/%x.%j.out
# Renders scripts/figures/fig_all_inputs_pairplot.py (27 x 27 panels; too heavy for a login node).
# Submit from the repository root: sbatch scripts/figures/all_inputs_pairplot.sbatch
cd "$SLURM_SUBMIT_DIR"
source env.sh
export MPLCONFIGDIR=$L_SCRATCH/mpl TEXMFVAR=$L_SCRATCH/texmf   # TeX/font caches node-local
time python3 scripts/figures/fig_all_inputs_pairplot.py
