#!/bin/bash
#SBATCH --job-name=phase17_download
#SBATCH --time=12:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=2
#SBATCH --partition=normal,owners
#SBATCH --output=/home/users/kkrao/lfmc_logs/%j.out
#SBATCH --error=/home/users/kkrao/lfmc_logs/%j.err
set -euo pipefail

PROJ=/oak/stanford/groups/konings/projects/rao_2020
SCR=$PROJ/code/lfmc_from_sar/scripts
source $PROJ/code/env/activate_lfmc.sh

# Years to cover (SM bins range 2015-04 -> 2026-09 in phase17_missing_*_bins.txt)
YEARS=$(seq 2015 2026 | sed 's/^/--year /' | tr '\n' ' ')

echo "[INFO] Downloading c02_match inputs..."
python $SCR/download_from_gcs.py $YEARS \
    --gcs-prefix inputs_250m_c02_match \
    --local-dir $PROJ/data/inputs_250m_c02_match

echo "[INFO] Downloading era5_rolling inputs..."
python $SCR/download_from_gcs.py $YEARS \
    --gcs-prefix era5_rolling \
    --local-dir $PROJ/data/era5_rolling

echo "[INFO] Download complete."
