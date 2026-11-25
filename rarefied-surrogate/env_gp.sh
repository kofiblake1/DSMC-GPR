#!/bin/bash
# GP / PyTorch environment: env.sh plus the torch module. Kept separate from env.sh because
# py-pytorch/2.4.1_py312 pulls in scipy 1.12.0 in place of the pinned py-scipy/1.16.0 (numpy stays 1.26.3).
# gpytorch 1.15.2 and linear_operator 0.6.1 are pure python, installed in $RAREFIED_VENV with --no-deps
# (pip would otherwise try to build scikit-learn, which gpytorch's core does not import).
#
# Usage:  source env_gp.sh

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
ml math >/dev/null 2>&1
ml py-pytorch/2.4.1_py312 >/dev/null 2>&1
