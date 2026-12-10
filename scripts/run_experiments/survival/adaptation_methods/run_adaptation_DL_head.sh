#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gpus-per-task=1
#SBATCH --time=120:00:00
#SBATCH --mem=80G
#SBATCH --qos=normal
#SBATCH --partition=h100
#SBATCH --nodelist=gauss
#SBATCH --job-name="DL_head_adapt_cmp"
#SBATCH --container-writable
#SBATCH --container-mounts="/storage/DSH/projects/camel_nki_uu:/camel_nki_uu_mount,/public_datasets/PublicDatasets/digital_pathology/TCGA/embeddings:/tcga_embeddings,/mnt/md0/data:/mnt_md0_data"
#SBATCH --container-image="/storage/DSH/projects/camel_nki_uu/enroot_images/base_pytorch_camel.sqsh"
#SBATCH --output="/storage/DSH/projects/camel_nki_uu/slurm_outputs/DL_head_adapt_cmp-%j.out"
#SBATCH --error="/storage/DSH/projects/camel_nki_uu/slurm_outputs/DL_head_adapt_cmp-%j.err"
#SBATCH --export=ALL
# =============================================================================
# Same adaptation recipe x every training strategy  (fills the DL / PFL / MeL x method table)
#   DL  : random init, run_mode train_test (no source training)
#   PFL : pre-trained checkpoint, run_mode test
#   MeL : meta-trained checkpoint, run_mode test
# All runs share configs/adaptation/adapt_methods.yaml -> identical recipes, protocol and episodes.
# Submit with:  WANDB_API_KEY=... sbatch DL_head_adapt_cmp.sh
# =============================================================================
set -Eeuo pipefail
: "${WANDB_API_KEY:?Export WANDB_API_KEY in the submitting shell (it is forwarded by --export=ALL)}"

export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="/camel_nki_uu_mount/CAMEL/src:/camel_nki_uu_mount/MIL-Lab${PYTHONPATH:+:$PYTHONPATH}"

cd /camel_nki_uu_mount/CAMEL

echo "============================================================"
echo "Environment"
echo "============================================================"
echo "Host: $(hostname)"
echo "Date: $(date)"
echo "Job ID: ${SLURM_JOB_ID:-not-set}"
echo "CONDA_DEFAULT_ENV=${CONDA_DEFAULT_ENV:-not-set}"
echo "Python: $(which python)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-not-set}"
echo "SLURM_GPUS_PER_TASK=${SLURM_GPUS_PER_TASK:-not-set}"

python -m pip --version
nvidia-smi

# =============================================================================
# Pinned runtime dependencies
# =============================================================================

echo
echo "Checking TorchSurv dependencies..."

if ! python - <<'PY'
from importlib.metadata import PackageNotFoundError, version

required = {
    "torchsurv": "0.1.6",
    "torchmetrics": "1.9.0",
    "lightning-utilities": "0.15.3",
}

ok = True

for package, expected in required.items():
    try:
        installed = version(package)
        print(f"{package}: {installed}")
        if installed != expected:
            print(f"Expected {expected}, found {installed}")
            ok = False
    except PackageNotFoundError:
        print(f"{package}: missing")
        ok = False

raise SystemExit(0 if ok else 1)
PY
then
    echo "Installing pinned TorchSurv dependencies..."

    cat > /tmp/camel-pip-constraints.txt <<'EOF'
torch==2.2.1
torchvision==0.17.1
torchaudio==2.2.1
torchsurv==0.1.6
torchmetrics==1.9.0
lightning-utilities==0.15.3
EOF

    python -m pip install \
        --no-cache-dir \
        --constraint /tmp/camel-pip-constraints.txt \
        torchsurv==0.1.6 \
        torchmetrics==1.9.0 \
        lightning-utilities==0.15.3
fi

python -m pip check



# =============================================================================
# Experiment configuration
# =============================================================================

SRC=/camel_nki_uu_mount/CAMEL/src

PROJECT="CAMEL_MULTI_Exp03_adaptation"
BASENAME="Exp03_adapt"

TASK="survival"
MODEL="MM"                         # MM | MM_Contrastive | RNA_only | WSI_only
#TARGET="TCGA-BLCA"
TARGETS=(
  "TCGA-BRCA"
  "TCGA-LUAD"
  "TCGA-KIRC"
  "TCGA-HNSC"
  "TCGA-BLCA"
)
RES="/camel_nki_uu_mount/results/experiments/FixedCohorts/${MODEL}/${TASK}"


ADAPT_CFG="$SRC/camel/configs/adaptation/adapt_methods.yaml"

BEST_PFL_RUN="likely-sweep-3"  # <-- best PFL sweep run
PFL_CFG="$RES/pretrain/Exp02/Exp02_MM_best_${BEST_PFL_RUN}_config.yaml"
PFL_CKPT="$RES/pretrain/Exp02/sweep/${BEST_PFL_RUN}/checkpoints"

BEST_MEL_RUN="zany-sweep-1"  # <-- best MeL sweep run
MEL_CFG="/camel_nki_uu_mount/results/experiments/FixedCohorts/MM/survival/meta/Exp02/Exp02_MM_best_${BEST_MEL_RUN}_config_meta.yaml"            # <-- best MeL config
MEL_CKPT="$RES/meta/Exp02/sweep/${BEST_MEL_RUN}/checkpoints"          # <-- best MeL sweep run

# METHODS=(full head lp_ft llrd lora meta)   # add `meta` to also apply K-step adaptation to every strategy
ADAPT_METHODS=(head) 
# learning_method | run_mode | base config | checkpoint dir ("" = none)
STRATEGIES=(
  "direct|train_test|$PFL_CFG|"
  # "pretrain|test|$PFL_CFG|$PFL_CKPT"
  # "meta|test|$MEL_CFG|$MEL_CKPT"
)

for METHOD in "${ADAPT_METHODS[@]}"; do
  for S in "${STRATEGIES[@]}"; do
    IFS='|' read -r LM MODE CFG CKPT <<< "$S"
    for C in "${TARGETS[@]}"; do
      echo "=== ${MODEL} | ${C} | strategy=${LM} | adaptation=${METHOD} | $(date) ==="

      python3 "$SRC/main_wandb.py" \
        --project_name "$PROJECT" \
        --run_mode "$MODE" \
        --base_config_path "$CFG" \
        --target_cohort "$C" \
        --model "$MODEL" \
        --task "$TASK" \
        --basename "${BASENAME}/${METHOD}" \
        --learning_method "$LM" \
        --adapt_config "$ADAPT_CFG" \
        --adapt_method "$METHOD" \
        --n_parallel 1 \
        --output_dir "$RES/$LM" \
        ${CKPT:+--checkpoint_dir "$CKPT"}
    done   # targets
  done     # strategies
done       # methods

echo "All experiments completed."
date

# Strategy x method table (+ check that all runs used the same episodes)
# for C in "${TARGETS[@]}"; do
#   python3 -m camel.utils.collect_adaptation_results "$RES" --contains "$BASENAME" "${MODEL}_target_${C}" \
#       -o "$RES/${BASENAME}_${MODEL}_${C}_adaptation_results.csv"
# done