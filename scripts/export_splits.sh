#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gpus-per-task=0
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --qos=normal
#SBATCH --partition=h200
#SBATCH --job-name="export_splits"
#SBATCH --container-mounts="/storage/DSH/projects/camel_nki_uu:/camel_nki_uu_mount,/mnt/md0/data:/mnt_md0_data"
#SBATCH --container-image="/storage/DSH/projects/camel_nki_uu/enroot_images/base_pytorch_camel.sqsh"
#SBATCH --output="/storage/DSH/projects/camel_nki_uu/slurm_outputs/export_splits-%j.out"
#SBATCH --error="/storage/DSH/projects/camel_nki_uu/slurm_outputs/export_splits-%j.out"
# =============================================================================
# Write splits/ (patients, source split, target splits, support sets, hashes) and check them against the
# patient IDs stored by every paper run.   Usage (login node):  sbatch scripts/export_splits.sh
# CPU only. Without SLURM: run the python command below inside the container, from the repository root.
# =============================================================================
set -euo pipefail
cd /camel_nki_uu_mount/CAMEL
export PYTHONPATH=/camel_nki_uu_mount/CAMEL/src:/camel_nki_uu_mount/MIL-Lab
CFG=src/camel/configs
python scripts/export_splits.py --out splits \
    --config  $CFG/Exp04/Exp04_MM_best_pretrain_likely-sweep-3_config.yaml \
    --adapt_config $CFG/Exp04/Exp04_adapt_methods.yaml \
    --grid    $CFG/Exp04_LearningCurves/learning_curves_full.yaml $CFG/Exp04_LearningCurves/learning_curves_meta.yaml \
    --results /camel_nki_uu_mount/results/experiments/FixedCohorts
