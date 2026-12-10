#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus-per-task=0
#SBATCH --time=120:00:00
#SBATCH --mem=6G
#SBATCH --partition=h200
#SBATCH --nodelist=euler
#SBATCH --job-name="md0_copy_data"
#SBATCH --qos=normal
#SBATCH --container-writable
#SBATCH --container-mounts="/storage/DSH/projects/camel_nki_uu:/camel_nki_uu_mount,/public_datasets/PublicDatasets/digital_pathology/TCGA/embeddings:/tcga_embeddings,/mnt/md0/data:/mnt_md0_data"
#SBATCH --container-image="/storage/DSH/projects/camel_nki_uu/enroot_images/base_pytorch_camel.sqsh"
#SBATCH --output="/storage/DSH/projects/camel_nki_uu/slurm_outputs/md0_copy-%j.out"
#SBATCH --error="/storage/DSH/projects/camel_nki_uu/slurm_outputs/md0_copy-%j.err"


# echo "Copying WSI embeds of BRCA cohorts set in hostname $(hostname) in : /mnt_md0_data/frignanese/CAMEL/wsi_embeds/all"
# mkdir -p /mnt_md0_data/frignanese/CAMEL/wsi_embeds/all
# cp -r /camel_nki_uu_mount/data/wsi/embeds/titan/BRCA_OV_KIRC_HNSC_LUAD/20x_512px_0px_overlap/features_conch_v15/. /mnt_md0_data/frignanese/CAMEL/wsi_embeds/all

# echo "Copying master .csv of RNAseq in hostname $(hostname) in : /mnt_md0_data/frignanese/CAMEL/03c_master_rnaseq_logcpm_filt.csv"
# cp -r /camel_nki_uu_mount/data/xena/processed/03c_master_rnaseq_logcpm_filt.csv /mnt_md0_data/frignanese/CAMEL/03c_master_rnaseq_logcpm_filt.csv


set -euo pipefail

# Directories
DEST_ROOT=/mnt_md0_data/frignanese/CAMEL
# WSI
DEST_WSI_EMBEDS=$DEST_ROOT/wsi_embeddings
WSI_EMBEDS_ROOT=../tcga_embeddings
CONCH_EMBEDS_SUFFIX=trident_processed/20x_512px_0px_overlap/features_conch_v15
SRC_BRCA_WSI_EMBEDS=$WSI_EMBEDS_ROOT/BRCA-OV-KIRK-HNSC-LUAD/$CONCH_EMBEDS_SUFFIX
SRC_SARC_WSI_EMBEDS=$WSI_EMBEDS_ROOT/SARC-LUSC-SKCM-COAD-BLCA-PRAD-STAD-LIHC-KIRP-CESC/$CONCH_EMBEDS_SUFFIX
# RNAseq
SRC_RNA_CSV=/camel_nki_uu_mount/data/xena/processed/03c_master_rnaseq_logcpm_filt.csv



mkdir -p "$DEST_WSI_EMBEDS"
echo "Copy starts: $(date) | Hostname: $(hostname)"

echo "Copying WSI embeds BRCA batch on $(hostname)..."
cp -av "$SRC_BRCA_WSI_EMBEDS/." "$DEST_WSI_EMBEDS/"

echo "Copying WSI embeds SARC batch on $(hostname)..."
cp -av "$SRC_SARC_WSI_EMBEDS/." "$DEST_WSI_EMBEDS/"

echo "Copying master RNAseq CSV on $(hostname) in: $DEST_ROOT"
cp "$SRC_RNA_CSV" "$DEST_ROOT/"

echo "Copy ends: $(date)"


