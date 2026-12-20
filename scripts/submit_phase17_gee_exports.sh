#!/bin/bash
#SBATCH --job-name=phase17_gee_submit
#SBATCH --time=2:00:00
#SBATCH --mem=8G
#SBATCH --partition=normal,owners
#SBATCH --output=/home/users/kkrao/lfmc_logs/%j.out
#SBATCH --error=/home/users/kkrao/lfmc_logs/%j.err
set -euo pipefail
source /oak/stanford/groups/konings/projects/rao_2020/code/env/activate_lfmc.sh
SCR=/oak/stanford/groups/konings/projects/rao_2020/code/lfmc_from_sar/scripts
C02=$(cat $SCR/phase17_missing_c02_bins.txt | tr '\n' ' ')
E5=$(cat $SCR/phase17_missing_era5_bins.txt | tr '\n' ' ')
echo "[INFO] Submitting c02_match exports for $(echo $C02 | wc -w) bins..."
python $SCR/export_gee_maps_c02_match.py --dates $C02
echo "[INFO] Submitting era5_rolling exports for $(echo $E5 | wc -w) bins..."
python $SCR/export_era5_rolling_climatology.py --dates $E5
echo "[INFO] All GEE tasks submitted."
