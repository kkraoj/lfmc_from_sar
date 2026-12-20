#!/bin/bash
#SBATCH --job-name=p17fv2
#SBATCH --output=%u/lfmc_logs/phase17_v2_%j.out
#SBATCH --error=%u/lfmc_logs/phase17_v2_%j.err
#SBATCH --time=4:00:00
#SBATCH --mem=96G
#SBATCH --cpus-per-task=8
#SBATCH --partition=konings,owners,normal

set -euo pipefail
mkdir -p "$HOME/lfmc_logs"
if [ $# -lt 1 ]; then echo "Usage: sbatch run_phase17_final_v2.sh <config.json>" >&2; exit 2; fi
CFG="$1"
echo "Config: $CFG"; cat "$CFG"; echo "---"
source /oak/stanford/groups/konings/projects/rao_2020/code/env/activate_lfmc.sh
python /oak/stanford/groups/konings/projects/rao_2020/code/lfmc_from_sar/scripts/phase17_final_v2.py "$CFG"
