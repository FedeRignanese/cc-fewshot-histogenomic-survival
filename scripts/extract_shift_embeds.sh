#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-task=1
#SBATCH --time=24:00:00
#SBATCH --mem=64G
#SBATCH --qos=normal
#SBATCH --partition=h200
#SBATCH --nodelist=euler
#SBATCH --job-name="shift_emb"
#SBATCH --container-writable
#SBATCH --container-mounts="/storage/DSH/projects/camel_nki_uu:/camel_nki_uu_mount,/public_datasets/PublicDatasets/digital_pathology/TCGA/embeddings:/tcga_embeddings,/mnt/md0/data:/mnt_md0_data"
#SBATCH --container-image="/storage/DSH/projects/camel_nki_uu/enroot_images/base_pytorch_camel.sqsh"
#SBATCH --output="/storage/DSH/projects/camel_nki_uu/slurm_outputs/shift_emb-%A_%a.out"
#SBATCH --error="/storage/DSH/projects/camel_nki_uu/slurm_outputs/shift_emb-%A_%a.err"
#SBATCH --export=ALL
# =============================================================================
# Extract patient-level embeddings (layers in shift_extract.yaml) for the shift diagnostics notebook.
#
#   sbatch run_extract_embeddings.sh                         # all representations, one after the other
#   sbatch --array=0-11 run_extract_embeddings.sh            # one task per entry: 0..N-1 from --list
#                                                            # (11 representations + "inputs" = 0-11)
#   ONLY="MM|PFL MM|MeL" sbatch run_extract_embeddings.sh    # a subset
#   ONLY="MMcontr|PFL MMcontr|MeL" sbatch run_extract_embeddings.sh   # the contrastive MM models only
#   DRY_RUN=1 sbatch run_extract_embeddings.sh               # check paths / checkpoints / layers only
#   MAX_PER_COHORT=40 sbatch run_extract_embeddings.sh       # quick test on a patient subsample
#   OVERWRITE=1 ...                                          # recompute existing .npz files
#
# The WSI features are read from /mnt_md0_data, which is LOCAL to each node: pin the job (--nodelist) to a
# node with the complete copy (check_wsi_nodes.sh). Slides that cannot be read are skipped and counted in
# the log and in each .npz ("n_skipped_slides"); a non-zero count means this node's copy is incomplete.
# Numbered list of representations (for --array):  python extract_embeddings.py --list
# =============================================================================
set -Eeuo pipefail

SHIFT_DIR=${SHIFT_DIR:-/camel_nki_uu_mount/CAMEL/src/camel/shift_embeddings}      # folder with extract_embeddings.py + shift_*.py
CONFIG=${CONFIG:-/camel_nki_uu_mount/CAMEL/src/camel/configs/shift_extract.yaml}
ONLY=${ONLY:-}                                          # space-separated list of representations to extract (default: all)
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="/camel_nki_uu_mount/CAMEL/src:/camel_nki_uu_mount/MIL-Lab:$SHIFT_DIR${PYTHONPATH:+:$PYTHONPATH}"

cd "$SHIFT_DIR"

echo "Host: $(hostname) | Job: ${SLURM_JOB_ID:-local} | Array task: ${SLURM_ARRAY_TASK_ID:-none} | $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

ARGS=(--config "$CONFIG")
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then ARGS+=(--index "$SLURM_ARRAY_TASK_ID"); fi
if [[ -n "${ONLY:-}" ]]; then read -r -a ONLY_ARR <<< "$ONLY"; ARGS+=(--only "${ONLY_ARR[@]}"); fi
if [[ "${DRY_RUN:-0}" == "1" ]]; then ARGS+=(--dry-run); fi
if [[ "${OVERWRITE:-0}" == "1" ]]; then ARGS+=(--overwrite); fi
if [[ -n "${MAX_PER_COHORT:-}" ]]; then ARGS+=(--max-per-cohort "$MAX_PER_COHORT"); fi

python3 extract_embeddings.py --list
python3 extract_embeddings.py "${ARGS[@]}"
echo "Done: $(date)"