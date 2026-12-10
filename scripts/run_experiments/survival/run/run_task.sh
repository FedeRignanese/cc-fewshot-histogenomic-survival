#!/bin/bash
# One job of a CAMEL job array (submitted by submit.sh; do not sbatch directly).
#   $1 = manifest (one line per array job, container path)   $2 = folder of this script (container path)
# Runs main_wandb.py for each target cohort of its manifest line, one after the other; a failing target does not
# stop the next ones (the job exits with an error at the end and lists the failed targets).
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gpus-per-task=1
#SBATCH --time=120:00:00
#SBATCH --mem=80G
#SBATCH --qos=normal
#SBATCH --partition=h200
#SBATCH --nodelist=euler
#SBATCH --container-writable
#SBATCH --container-mounts="/storage/DSH/projects/camel_nki_uu:/camel_nki_uu_mount,/public_datasets/PublicDatasets/digital_pathology/TCGA/embeddings:/tcga_embeddings,/mnt/md0/data:/mnt_md0_data"
#SBATCH --container-image="/storage/DSH/projects/camel_nki_uu/enroot_images/base_pytorch_camel.sqsh"
#SBATCH --output="/storage/DSH/projects/camel_nki_uu/slurm_outputs/%x-%A_%a.out"
#SBATCH --error="/storage/DSH/projects/camel_nki_uu/slurm_outputs/%x-%A_%a.err"
#SBATCH --export=ALL

set -Eeuo pipefail
MANIFEST="$1"
SCRIPTS_DIR="$2"
JOB_ID="${SLURM_ARRAY_TASK_ID:?run through submit.sh (SLURM job array)}"

LINE="$(sed -n "$((JOB_ID + 1))p" "$MANIFEST")"
[[ -n "$LINE" ]] || { echo "no line $((JOB_ID + 1)) in $MANIFEST" >&2; exit 1; }
IFS=$'\t' read -r PROJECT EXP TASK MODEL METHOD RUN_MODE BASE_CONFIG CKPT_DIR TARGETS ADAPT_CFG ADAPT_METHOD EXTRA <<< "$LINE"
IFS=',' read -ra TARGET_LIST <<< "$TARGETS"

echo "============================================================"
echo "job ${JOB_ID}: ${MODEL} | ${METHOD} | ${RUN_MODE} | targets: ${TARGETS} | $(hostname)"
echo "config: ${BASE_CONFIG}"
echo "checkpoints: ${CKPT_DIR}"
echo "============================================================"

if [[ "${SKIP_ENV:-0}" != "1" ]]; then
    # shellcheck source=/dev/null
    source "${SCRIPTS_DIR}/common_env.sh"
fi

ARGS=(--project_name "$PROJECT" --run_mode "$RUN_MODE" --base_config_path "$BASE_CONFIG"
      --model "$MODEL" --task "$TASK" --basename "$EXP"
      --learning_method "$METHOD" --adapt_config "$ADAPT_CFG" --adapt_method "$ADAPT_METHOD"
      --n_parallel 1 --output_dir "/camel_nki_uu_mount/results/experiments/FixedCohorts/${MODEL}/${TASK}/${METHOD}")
if [[ "$CKPT_DIR" != "-" ]]; then ARGS+=(--checkpoint_dir "$CKPT_DIR"); fi
if [[ "$EXTRA" != "-" ]]; then read -ra EXTRA_ARGS <<< "$EXTRA"; ARGS+=("${EXTRA_ARGS[@]}"); fi

failed=()
for TARGET in "${TARGET_LIST[@]}"; do
    echo "=== ${MODEL} | ${METHOD} on ${TARGET}: start $(date)"
    if "${CAMEL_PYTHON:-python3}" "${CAMEL_MAIN:-/camel_nki_uu_mount/CAMEL/src/main_wandb.py}" "${ARGS[@]}" --target_cohort "$TARGET"; then
        echo "=== ${MODEL} | ${METHOD} on ${TARGET}: finished $(date)"
    else
        echo "=== ${MODEL} | ${METHOD} on ${TARGET}: FAILED $(date)" >&2; failed+=("$TARGET")
    fi
done
if [[ ${#failed[@]} -gt 0 ]]; then echo "failed targets: ${failed[*]}" >&2; exit 1; fi