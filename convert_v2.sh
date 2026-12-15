#!/bin/bash
#PBS -l select=1:system=crux
#PBS -l walltime=00:30:00
#PBS -l filesystems=home:eagle
#PBS -q debug
#PBS -A generator
#PBS -N convert_v2_extxyz
#PBS -o /home/ishanthewizard/oact_utils/logs/convert_v2_extxyz.out
#PBS -e /home/ishanthewizard/oact_utils/logs/convert_v2_extxyz.err

cd /home/ishanthewizard/oact_utils

source /home/ishanthewizard/.bashrc
conda activate oact

python -m oact_utilities.scripts.convert_all_to_xyzs \
    --base-dir /eagle/BLASTNet \
    --cache-dir /eagle/BLASTNet/metrics_cache \
    --output /eagle/BLASTNet/fairchem_data_ishan/v2_all_structures.extxyz \
    --workers 32
