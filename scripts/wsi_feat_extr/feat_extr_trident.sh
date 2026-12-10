#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=120G
#SBATCH --partition=l40s
#SBATCH --nodelist=maryam
#SBATCH --qos=normal
#SBATCH --time=3-00:00:00
#SBATCH --container-writable
#SBATCH --job-name=BRCA_trident_embed
#SBATCH --output="/storage/DSH/projects/camel_nki_uu/slurm_outputs/trident_embed_BRCA_%j.out"
#SBATCH --error="/storage/DSH/projects/camel_nki_uu/slurm_outputs/trident_embed_BRCA_%j.err"
#SBATCH --container-image="/storage/DSH/projects/camel_nki_uu/enroot_images/pytorch_trident.sqsh"
#SBATCH --container-mounts="/storage/DSH/projects/camel_nki_uu:/camel_nki_uu_mount,/mnt/md0/data:/mnt_md0_data"

echo "Starting Trident embedding extraction of BRCA-OV-KIRC-HNSC-LUAD on:"
date


# Set variables
#BASE_WSI_DIR="" #slides are already in the local server here
WSI_DIR="/mnt_md0_data/frignanese/CAMEL/wsi/BRCA_OV_KIRC_HNSC_LUAD/raw" #since i've downloaded them here
OUTPUT_DIR="/camel_nki_uu_mount/CAMEL/data/wsi/embeds/titan/BRCA_OV_KIRC_HNSC_LUAD"
SLIDE_ENCODER="titan"
MAG=20
PATCH_SIZE=512
MAX_WORKERS=12

# create directory to download embeddings
echo "Creating output directory "
mkdir -p "${OUTPUT_DIR}"

# Change to the directory containing the script
cd /camel_nki_uu_mount/CAMEL/data/trident


#install trident
pip install -e .

# Run the Python script for embedding extraction

echo "Running the embedding extraction script..."
python3 run_batch_of_slides.py \
    --task "feat" \
    --wsi_dir "${WSI_DIR}" \
    --job_dir "${OUTPUT_DIR}" \
    --slide_encoder "${SLIDE_ENCODER}" \
    --mag "${MAG}" \
    --patch_size "${PATCH_SIZE}" \
    --max_workers "${MAX_WORKERS}" \
    --skip_errors