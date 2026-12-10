#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus-per-task=0
#SBATCH --time=120:00:00
#SBATCH --mem=6G
#SBATCH --partition=h200
#SBATCH --qos=normal
#SBATCH --nodelist=euler
#SBATCH --job-name="gen_configs"
#SBATCH --container-writable
#SBATCH --container-mounts="/storage/DSH/projects/camel_nki_uu:/camel_nki_uu_mount,/mnt/md0/data:/mnt_md0_data"
#SBATCH --container-image="/storage/DSH/projects/camel_nki_uu/enroot_images/base_pytorch_camel.sqsh"
#SBATCH --output="/storage/DSH/projects/camel_nki_uu/slurm_outputs/gen_configs-%j.out"
#SBATCH --error="/storage/DSH/projects/camel_nki_uu/slurm_outputs/gen_configs-%j.err"

set -e

# ------ Generate episodes and configs for each model-cohort combination
EXP_BASENAME="EXP_VFC_class"  

BASE_CONFIG="/camel_nki_uu_mount/CAMEL/src/camel/configs/base_class.yaml"
OUTPUT_DIR="/camel_nki_uu_mount/results/experiments/FixedCohorts"
CONFIG_DIR="${OUTPUT_DIR}/${EXP_BASENAME}/configs"

# model variants (names must match your generate_configs.py)
MODELS=(
   "WSI_only"
   "RNA_only"
   "MM"
   "MM_Contrastive" 
)

TASKS=(
        "classification"
        "survival"
)

echo ""
echo "Generating model-specific configs from $BASE_CONFIG"

python3 /camel_nki_uu_mount/CAMEL/src/camel/generate_configs_class.py \
        --base_config $BASE_CONFIG \
        --exp_basename $EXP_BASENAME \
        --output_dir $OUTPUT_DIR \
        --models "${MODELS[@]}" \
        --tasks "${TASKS[@]}"

echo "✅ Configs generated"

