#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-task=1
#SBATCH --mem=120G
#SBATCH --partition=l40s
#SBATCH --nodelist=maryam
#SBATCH --qos=normal
#SBATCH --time=3-00:00:00
#SBATCH --container-writable
#SBATCH --job-name=alltrident
#SBATCH --container-image="/storage/DSH/projects/camel_nki_uu/enroot_images/pytorch_trident.sqsh"
#SBATCH --container-mounts="/storage/DSH/projects/camel_nki_uu:/camel_nki_uu_mount,/mnt/md0/data:/mnt_md0_data"
#SBATCH --output="/storage/DSH/projects/camel_nki_uu/slurm_outputs/trident_alltasks_%j.out"
#SBATCH --error="/storage/DSH/projects/camel_nki_uu/slurm_outputs/trident_alltasks_%j.err"

echo "Starting Trident embedding extraction of BLCA_CESC on:"
date


# Set variables
#BASE_WSI_DIR="" #slides are already in the local server here 
WSI_DIR="/mnt_md0_data/frignanese/CAMEL/wsi/BLCA_CESC/raw" # were you downloaded the raw files
OUTPUT_DIR="/camel_nki_uu_mount/data/wsi/embeds/titan/BLCA_CESC"
SLIDE_ENCODER="conch_v15"
MAG=20
PATCH_SIZE=512
MAX_WORKERS=12

# create directory to download embeddings
echo "Creating output directory "
mkdir -p "${OUTPUT_DIR}"

# Change to the directory containing the trident .py file for embedding extraction
cd /camel_nki_uu_mount/data/trident

#install trident
pip install -e .

# Run the Python script for embedding extraction
echo "Running the embedding extraction script (all tasks: processing, patching, feature extraction)..."
python3 run_batch_of_slides.py \
    --task "seg" \
    --wsi_dir "${WSI_DIR}" \
    --job_dir "${OUTPUT_DIR}" \
    --max_workers "${MAX_WORKERS}" \
    --skip_errors \
    --search_nested \
    --patch_encoder "${SLIDE_ENCODER}" \
    --mag "${MAG}" \
    --patch_size "${PATCH_SIZE}" \

echo "Finished Trident embedding extraction of BLCA_CESC on:"
date