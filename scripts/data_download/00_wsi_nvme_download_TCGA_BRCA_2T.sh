#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:0
#SBATCH --partition=l40s
#SBATCH --nodelist=maryam
#SBATCH --mem=8G
#SBATCH --qos=normal
#SBATCH --job-name="downBRCA_2T_nvme"
#SBATCH --time=120:00:00
#SBATCH --container-writable
#SBATCH --container-mounts="/storage/DSH/projects/camel_nki_uu:/camel_nki_uu_mount,/mnt/md0/data:/mnt_md0_data"
#SBATCH --container-image="/storage/DSH/projects/camel_nki_uu/enroot_images/base_pytorch_camel.sqsh"
#SBATCH --output="/storage/DSH/projects/camel_nki_uu/slurm_outputs/download_TCGA_BRCA_%j.out"
#SBATCH --error="/storage/DSH/projects/camel_nki_uu/slurm_outputs/download_TCGA_BRCA_%j.err"


echo "starting download in NVMe (maryam) of TCGA data BRCA-OV-KIRC-HNSC-LUAD_2.71TB on:"
date

echo "current working directory: "
pwd


# create directory to download data in fast NVMe
mkdir -p /mnt_md0_data/frignanese/CAMEL/wsi/BRCA_OV_KIRC_HNSC_LUAD/raw

# download the manifest
./gdc-client download -m /camel_nki_uu_mount/data/wsi/download_manifests/gdc_manifest.2025-05-22.203901_BRCA-OV-KIRK-HNSC-LUAD_2.71TB.txt -d /mnt_md0_data/frignanese/CAMEL/wsi/BRCA_OV_KIRC_HNSC_LUAD/raw --debug --log-file /camel_nki_uu_mount/CAMEL/data/wsi/download_manifests/logfile-BRCA_OV_KIRC_HNSC_LUAD-2.71TB.txt

echo "ending download TCGA data on:"
date
