#!/bin/bash
# Parameter sweep over the fiber evolution law (k0, k1, kd), as a SLURM array job.
#
# Usage (e.g. on PSC Bridges-2):
#   sbatch --array=0-99%20 sweep.sbatch            # 100 tasks, at most 20 concurrent
#   python sweep.py --geometry 2post --merge       # after the array completes
#
# Each task scores a strided slice of the candidate grid and writes
# output/sweep_<geometry>/results_task<ID>.npz; --merge concatenates them.
# Tune the grid and array size below: keep ntasks in sync with --ntasks.

#SBATCH --job-name=fiber-sweep
#SBATCH --array=0-99
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00

set -euo pipefail
cd "$(dirname "$0")"

GEOMETRY="${GEOMETRY:-2post}"
K0="${K0:-1e-3:1e-2:10}"
K1="${K1:-1e-3:1e-2:10}"
KD="${KD:-1e-4:1e-3:10}"
NTASKS="${NTASKS:-100}"

# shellcheck disable=SC2086
.venv/bin/python sweep.py --geometry "$GEOMETRY" --k0 "$K0" --k1 "$K1" --kd "$KD" \
    --ntasks "$NTASKS" --task "${SLURM_ARRAY_TASK_ID:-0}"
