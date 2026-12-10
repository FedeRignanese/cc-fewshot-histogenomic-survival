#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus-per-task=0
#SBATCH --time=120:00:00
#SBATCH --mem=8G
#SBATCH --partition=h200
#SBATCH --qos=normal
#SBATCH --nodelist=euler
#SBATCH --job-name="nvme_wsi_paths_collect"
#SBATCH --container-writable
#SBATCH --container-mounts="/storage/DSH/projects/camel_nki_uu:/camel_nki_uu_mount,/public_datasets/PublicDatasets/digital_pathology/TCGA/embeddings:/tcga_embeddings,/mnt/md0/data:/mnt_md0_data"
#SBATCH --container-image="/storage/DSH/projects/camel_nki_uu/enroot_images/base_pytorch_camel.sqsh"
#SBATCH --output="/storage/DSH/projects/camel_nki_uu/slurm_outputs/04b_collect_wsi-%j.out"
#SBATCH --error="/storage/DSH/projects/camel_nki_uu/slurm_outputs/04b_collect_wsi-%j.err"

WSI_EMBEDS_DIR=/mnt_md0_data/frignanese/CAMEL/wsi_embeddings
CLINICAL_DF_PATH=/camel_nki_uu_mount/data/xena/processed/02c_master_clinical_proc_final.csv
OUTPUT_DIR=/camel_nki_uu_mount/data/wsi


echo "Running /camel_nki_uu_mount/CAMEL/scripts/04_collect_wsi_paths.sh on $(hostname) to record paths of WSI embeds in fast NVMe memory"

echo ""
echo "Start: $(date)"

python3 /camel_nki_uu_mount/CAMEL/src/camel/data/04_collect_wsi_embeds_paths.py \
    --wsi_embeds_dir $WSI_EMBEDS_DIR \
    --clinical_df $CLINICAL_DF_PATH \
    --output_dir $OUTPUT_DIR


echo "Paths to WSI emebddings successfully collected!"
echo ""
echo "End: $(date)"
