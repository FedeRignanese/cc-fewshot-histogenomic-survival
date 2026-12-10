#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-task=1
#SBATCH --time=120:00:00
#SBATCH --mem=80G
#SBATCH --qos=normal
#SBATCH --partition=h200
#SBATCH --nodelist=euler
#SBATCH --job-name="PFLclasWSItraintest"
#SBATCH --container-writable
#SBATCH --container-mounts="/storage/DSH/projects/camel_nki_uu:/camel_nki_uu_mount,/public_datasets/PublicDatasets/digital_pathology/TCGA/embeddings:/tcga_embeddings,/mnt/md0/data:/mnt_md0_data"
#SBATCH --container-image="/storage/DSH/projects/camel_nki_uu/enroot_images/base_pytorch_camel.sqsh"
#SBATCH --output="/storage/DSH/projects/camel_nki_uu/slurm_outputs/traintest_pretrain-WSI_class%j.out"
#SBATCH --error="/storage/DSH/projects/camel_nki_uu/slurm_outputs/traintest_pretrain-WSI_class%j.err"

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

# This script runs pre-train/fine-tune experiments with:
# 0. Multi-Process Wandb Sweep (hyperparameter tuning with multiple runs in parallel)
# 1. Fixed train/validation (source) & target cohorts (instead of leave-one-cohort-out) 
# 2. Generate model-specific configs from base_config on-the-fly for each cohort 

########################################################################


# ------ Install torchsurv
echo ""
echo "Installing torchsurv inside container..."
pip install --no-cache-dir torchsurv
echo ""

# ------ Generate episodes and configs for each model-cohort combination
PROJECT="CAMEL_WSI_Exp02"  

EXP_BASENAME="Exp02"  
LEARNING_METHOD="pretrain"        # options: meta, direct, pretrain, pretrain_meta
RUN_MODE="train_test"

# Configs will be generated on-the-fly by main_wandb.py using generate_config() function, based on these base configs:
# BASE_CONFIG="/camel_nki_uu_mount/CAMEL/src/camel/configs/base.yaml"
# SWEEP_CFG="/camel_nki_uu_mount/CAMEL/src/camel/configs/sweep_config_meta.yaml"

BASE_CONFIG="/camel_nki_uu_mount/results/experiments/FixedCohorts/WSI_only/survival/pretrain/Exp02/Exp02_base_pretrain_direct.yaml"


CKPT_SWEEP_RUN_NAME="ethereal-sweep-5"   # name of the sweep run with the checkpoints to test (for survival); must match the actual sweep run name in wandb

TASKS=(
    "classification"
    #"survival"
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
   "WSI_only"
   # "RNA_only"
   # "MM"
   # "MM_Contrastive" 
)




# --------------------------------- Run Experiments --------------------------------------- 
echo ""
echo "Starting test experiments on $(hostname)"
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
            
            
            # Directory with checkpoints of meta-trained model to adapt and test on target cohort. Required only for test mode, ignored otherwise.
            #CHECKPOINTS_BASE_DIR="/camel_nki_uu_mount/results/experiments/FixedCohorts/${MODEL}/survival/pretrain/Exp02"
            #ckpt_dir="${CHECKPOINTS_BASE_DIR}/sweep/${CKPT_SWEEP_RUN_NAME}/checkpoints"

            OUTPUT_DIR="/camel_nki_uu_mount/results/experiments/FixedCohorts/${MODEL}/${TASK}/${LEARNING_METHOD}"

            # --mode and --checkpoint_dir disabled: mode is derived internally, no checkpoint for sweep runs
            python3 /camel_nki_uu_mount/CAMEL/src/main_wandb.py \
                --project_name "$PROJECT" \
                --run_mode "$RUN_MODE" \
                --base_config_path "$BASE_CONFIG" \
                --target_cohort "$COHORT" \
                --model "$MODEL" \
                --task "$TASK" \
                --basename "$EXP_BASENAME" \
                --learning_method "$LEARNING_METHOD" \
                --n_parallel 1 \
                --output_dir "$OUTPUT_DIR" \
                
               

            echo "=== Finished ${MODEL} on ${COHORT} ==="
            echo
        done
    done
done

echo "All experiments completed."
date

