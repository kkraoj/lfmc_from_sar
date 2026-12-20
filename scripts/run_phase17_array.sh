#!/bin/bash
#SBATCH --job-name=phase17_map
#SBATCH --time=6:00:00
#SBATCH --mem=192G
#SBATCH --cpus-per-task=4
#SBATCH --partition=normal,owners
#SBATCH --output=/home/users/kkrao/lfmc_logs/phase17_%A_%a.out
#SBATCH --error=/home/users/kkrao/lfmc_logs/phase17_%A_%a.err
set -euo pipefail

SCR=/oak/stanford/groups/konings/projects/rao_2020/code/lfmc_from_sar/scripts
OUT=/oak/stanford/groups/konings/projects/rao_2020/data/lfmc_maps

source /oak/stanford/groups/konings/projects/rao_2020/code/env/activate_lfmc.sh

TARGET=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$SCR/phase17_targets.txt")
if [ -z "$TARGET" ]; then
  echo "[ERROR] No target date for index $SLURM_ARRAY_TASK_ID"; exit 2
fi

OUT_TIF="$OUT/lfmc_map_${TARGET}_phase17.tif"
if [ -s "$OUT_TIF" ]; then
  echo "[INFO] $OUT_TIF exists — skipping."; exit 0
fi

echo "[INFO] Target: $TARGET  (array idx $SLURM_ARRAY_TASK_ID)"
python -u "$SCR/make_lfmc_map.py" --date "$TARGET"
