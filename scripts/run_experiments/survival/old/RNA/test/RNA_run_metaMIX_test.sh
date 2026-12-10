#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gpus-per-task=1
#SBATCH --time=120:00:00
#SBATCH --mem=80G
#SBATCH --qos=normal
#SBATCH --partition=h100
#SBATCH --nodelist=gauss
#SBATCH --job-name="RNA_metaMIX_surv_test"
#SBATCH --container-writable
#SBATCH --container-mounts="/storage/DSH/projects/camel_nki_uu:/camel_nki_uu_mount,/public_datasets/PublicDatasets/digital_pathology/TCGA/embeddings:/tcga_embeddings,/mnt/md0/data:/mnt_md0_data"
#SBATCH --container-image="/storage/DSH/projects/camel_nki_uu/enroot_images/base_pytorch_camel.sqsh"
#SBATCH --output="/storage/DSH/projects/camel_nki_uu/slurm_outputs/test_rna_metaMIX_surv-%j.out"
#SBATCH --error="/storage/DSH/projects/camel_nki_uu/slurm_outputs/test_rna_metaMIX_surv-%j.err"
#SBATCH --export=ALL

set -Eeuo pipefail

# =============================================================================
# Environment
# =============================================================================

#source /opt/conda/etc/profile.d/conda.sh
#conda activate base

export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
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
PROJECT="CAMEL_Exp04"  

EXP_BASENAME="Exp04"  
LEARNING_METHOD="meta"        # options: meta, direct, pretrain, pretrain_meta


# Configs will be generated on-the-fly by main_wandb.py using generate_config() function, based on these base configs:
# BASE_CONFIG="/camel_nki_uu_mount/CAMEL/src/camel/configs/base.yaml"
# SWEEP_CFG="/camel_nki_uu_mount/CAMEL/src/camel/configs/sweep_config_meta.yaml"


CKPT_SWEEP_RUN_NAME="absurd-sweep-1"   # name of the sweep run with the checkpoints to test; must match the actual sweep run name in wandb
BASE_CONFIG="/camel_nki_uu_mount/CAMEL/src/camel/configs/Exp04/Exp04_RNA_metaMIX_absurd-sweep-1_config.yaml"            # <-- best MeL config
ADAPT_CFG="/camel_nki_uu_mount/CAMEL/src/camel/configs/Exp04/Exp04_adapt_methods.yaml"
METHOD="head" 

TASKS=(
    "survival"
)

TARGETS=(
  "TCGA-BRCA"
  "TCGA-LUAD"
  "TCGA-KIRC"
  "TCGA-HNSC"
  "TCGA-BLCA"
)

# model variants (names must match your generate_configs.py)
MODELS=(
   "RNA_only"
)




# --------------------------------- Run Experiments --------------------------------------- 
echo ""
echo "Starting test experiments on $(hostname)"
date

: "${WANDB_API_KEY:?export WANDB_API_KEY in ~/.bashrc}"

for TASK in "${TASKS[@]}"; do
    echo "==============================="
    echo "=== Task: ${TASK} ==="
    echo "==============================="
    
    

    for COHORT in "${TARGETS[@]}"; do
        echo "==============================="
        echo "=== Cohort: ${COHORT} ==="
        echo "==============================="

        for MODEL in "${MODELS[@]}"; do
        
            echo "=== Running ${MODEL} on ${COHORT} (task: ${TASK}) ==="
            
            
            # Directory with checkpoints of meta-trained model to adapt and test on target cohort. Required only for test mode, ignored otherwise.
            CHECKPOINTS_BASE_DIR="/camel_nki_uu_mount/results/experiments/FixedCohorts/${MODEL}/survival/${LEARNING_METHOD}/Exp02"
            ckpt_dir="${CHECKPOINTS_BASE_DIR}/sweep/${CKPT_SWEEP_RUN_NAME}/checkpoints"

            OUTPUT_DIR="/camel_nki_uu_mount/results/experiments/FixedCohorts/${MODEL}/${TASK}/${LEARNING_METHOD}"

            # --mode and --checkpoint_dir disabled: mode is derived internally, no checkpoint for sweep runs
            python3 /camel_nki_uu_mount/CAMEL/src/main_wandb.py \
                --project_name "$PROJECT" \
                --run_mode "test" \
                --base_config_path "$BASE_CONFIG" \
                --target_cohort "$COHORT" \
                --model "$MODEL" \
                --task "$TASK" \
                --basename "$EXP_BASENAME" \
                --learning_method "$LEARNING_METHOD" \
                --adapt_config "$ADAPT_CFG" \
                --adapt_method "$METHOD" \
                --n_parallel 1 \
                --output_dir "$OUTPUT_DIR" \
                --checkpoint_dir "$ckpt_dir"
               

            echo "=== Finished ${MODEL} on ${COHORT} ==="
            echo
        done
    done
done

echo "All experiments completed."
date

