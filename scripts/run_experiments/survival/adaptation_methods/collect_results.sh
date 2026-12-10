#!/bin/bash
#SBATCH --job-name="adapt_collect"
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=01:00:00
#SBATCH --mem=8G
#SBATCH --qos=normal
#SBATCH --partition=h200
#SBATCH --container-writable
#SBATCH --container-mounts="/storage/DSH/projects/camel_nki_uu:/camel_nki_uu_mount,/public_datasets/PublicDatasets/digital_pathology/TCGA/embeddings:/tcga_embeddings,/mnt/md0/data:/mnt_md0_data"
#SBATCH --container-image="/storage/DSH/projects/camel_nki_uu/enroot_images/base_pytorch_camel.sqsh"
#SBATCH --output="/storage/DSH/projects/camel_nki_uu/slurm_outputs/%x-%j.out"
#SBATCH --error="/storage/DSH/projects/camel_nki_uu/slurm_outputs/%x-%j.err"
#SBATCH --export=ALL
# Builds the strategy x method table for one MODEL/TARGET once all jobs have finished (submit_all.sh chains it).
set -Eeuo pipefail
source "${ADAPT_DIR:-/camel_nki_uu_mount/CAMEL/scripts/run_experiments/survival/adaptation}/common.sh"
cd "$CAMEL"
OUT="$RES/${BASENAME}_${MODEL}_${TARGET}_adaptation_results.csv"
python3 -m camel.utils.collect_adaptation_results "$RES" --contains "$BASENAME" "${MODEL}_target_${TARGET}" -o "$OUT"
echo "Table written to $OUT"
