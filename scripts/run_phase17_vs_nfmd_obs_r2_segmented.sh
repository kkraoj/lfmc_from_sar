#!/bin/bash
#SBATCH --job-name=phase17_nfmd_r2_seg
#SBATCH --output=%u/lfmc_logs/phase17_nfmd_r2_seg_%j.out
#SBATCH --error=%u/lfmc_logs/phase17_nfmd_r2_seg_%j.err
#SBATCH --time=01:00:00
#SBATCH --mem=160G
#SBATCH --cpus-per-task=4
#SBATCH --partition=normal,owners

set -euo pipefail
mkdir -p "$HOME/lfmc_logs"
source /oak/stanford/groups/konings/projects/rao_2020/code/env/activate_lfmc.sh
cd /oak/stanford/groups/konings/projects/rao_2020/code/lfmc_from_sar/scripts
python -u phase17_vs_nfmd_obs_r2_segmented.py
