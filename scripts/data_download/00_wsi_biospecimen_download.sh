#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:0
#SBATCH --partition=l40s
#SBATCH --nodelist=maryam
#SBATCH --mem=8G
#SBATCH --qos=normal
#SBATCH --job-name="TCGA_biospec_download"
#SBATCH --time=120:00:00
#SBATCH --container-writable
#SBATCH --container-mounts="/storage/DSH/projects/camel_nki_uu:/camel_nki_uu_mount"
#SBATCH --container-image="/storage/DSH/projects/camel_nki_uu/enroot_images/base_pytorch_camel.sqsh"
#SBATCH --output="/storage/DSH/projects/camel_nki_uu/slurm_outputs/download_TCGA_biospec_%j.out"
#SBATCH --error="/storage/DSH/projects/camel_nki_uu/slurm_outputs/download_TCGA_biospec_%j.err"



echo "current working directory: "
pwd


# create directory to download data in fast NVMe
mkdir -p /camel_nki_uu_mount/data/metadata

echo "starting download Biospecimen 20 TCGA cohorts on:"
date

# download the manifest
./gdc-client download -m /camel_nki_uu_mount/data/wsi/download_manifests/gdc_manifest.biospecimens.txt -d /camel_nki_uu_mount/data/metadata --debug --log-file /camel_nki_uu_mount/data/wsi/download_manifests/logfile-biospecimen.txt 

echo "ending download TCGA biospecimen on:"
date
