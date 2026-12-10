#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-task=1
#SBATCH --time=120:00:00
#SBATCH --mem=80G
#SBATCH --qos=normal
#SBATCH --partition=h100
#SBATCH --nodelist=gauss
#SBATCH --job-name="RNA_pretrain_weep"
#SBATCH --container-writable
#SBATCH --container-mounts="/storage/DSH/projects/camel_nki_uu:/camel_nki_uu_mount,/public_datasets/PublicDatasets/digital_pathology/TCGA/embeddings:/tcga_embeddings,/mnt/md0/data:/mnt_md0_data"
#SBATCH --container-image="/storage/DSH/projects/camel_nki_uu/enroot_images/base_pytorch_camel.sqsh"
#SBATCH --output="/storage/DSH/projects/camel_nki_uu/slurm_outputs/run_pretrain_rna-%j.out"
#SBATCH --error="/storage/DSH/projects/camel_nki_uu/slurm_outputs/run_pretrain_rna-%j.err"

set -e

# 1. Pre-process data (Survival info, RNAseq, WSI feature extraction)
# 2. Move WSI to nvme for faster access during training
# 3. Collect WSI paths from nvme 
# 4. Match modalities
# 4. Generate configs: 
#    a. for all model-cohort combinations (with generate_configs.py, before running experiments)
#    b. on-the-fly when running the experiment (with generate_config() function in main_wandb.py) 
# 5. Run experiment 

#########################################################################

# This script runs meta-learning experiments with:
# 0. Multi-Process Wandb Sweep (hyperparameter tuning with multiple runs in parallel)
# 1. Fixed train, validation & target cohorts (instead of leave-one-cohort-out) 
# 2. Generate model-specific configs from base_config on-the-fly for each cohort 

########################################################################


# ------ Install torchsurv
echo ""
echo "Installing torchsurv inside container..."
pip install --no-cache-dir torchsurv
echo ""

# ------ Generate episodes and configs for each model-cohort combination
PROJECT="CAMEL_RNA_Exp02"  
EXP_BASENAME="Exp02"  

LEARNING_METHOD="pretrain"          # options: meta, direct, pretrain, pretrain_meta
RUN_MODE="sweep"                    # options: train_test, test (train_test runs both training and testing, test only runs testing using saved checkpoints - set CHECKPOINTS_BASE_DIR accordingly)


# Configs will be generated on-the-fly by main_wandb.py using generate_config() function, based on these base configs:
BASE_CONFIG="/camel_nki_uu_mount/CAMEL/src/camel/configs/base.yaml"
# BASE_CONFIG="/camel_nki_uu_mount/CAMEL/src/camel/configs/SmokeTest/base_ST.yaml"

SWEEP_CFG="/camel_nki_uu_mount/CAMEL/src/camel/configs/sweep_config_${LEARNING_METHOD}_RNA.yaml"
# SWEEP_CFG="/camel_nki_uu_mount/CAMEL/src/camel/configs/SmokeTest/sweep_config_${LEARNING_METHOD}_ST.yaml"


TASKS=(
    #"classification"
    "survival"
)

TARGETS=(
  "TCGA-BRCA"
#   "TCGA-LUAD"
#   "TCGA-KIRC"
#   "TCGA-HNSC"
#   "TCGA-BLCA"
)

# model variants (names must match your generate_configs.py)
MODELS=(
   #"WSI_only"
   "RNA_only"
   # "MM"
   # "MM_Contrastive" 
)


# Directory with checkpoints of meta-trained model to adapt and test on target cohort. Required only for test mode, ignored otherwise.
# CHECKPOINTS_BASE_DIR="/camel_nki_uu_mount/..."

# --------------------------------- Run Experiments --------------------------------------- 
echo ""
echo "Starting experiments on $(hostname)"
date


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

            OUTPUT_DIR="/camel_nki_uu_mount/results/experiments/FixedCohorts/${MODEL}/${TASK}/${LEARNING_METHOD}"
            # ckpt_path="${CHECKPOINTS_BASE_DIR}/res/${MODEL}_leaveout_${COHORT}/train_test/meta/checkpoints/"

            # --mode and --checkpoint_dir disabled: mode is derived internally, no checkpoint for sweep runs
            python3 /camel_nki_uu_mount/CAMEL/src/main_wandb.py \
                --project_name "$PROJECT" \
                --run_mode "$RUN_MODE" \
                --base_config_path "$BASE_CONFIG" \
                --target_cohort "$COHORT" \
                --model "$MODEL" \
                --task "$TASK" \
                --sweep_config "$SWEEP_CFG" \
                --basename "$EXP_BASENAME" \
                --learning_method "$LEARNING_METHOD" \
                --n_parallel 1 \
                --output_dir "$OUTPUT_DIR" 
               

            echo "=== Finished ${MODEL} on ${COHORT} ==="
            echo
        done
    done
done

echo "All experiments completed."
date

