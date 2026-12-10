#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:0
#SBATCH --partition=l40s
#SBATCH --nodelist=khayyam
#SBATCH --mem=8G
#SBATCH --qos=normal
#SBATCH --job-name="downTCGT_1T_nvme"
#SBATCH --time=120:00:00
#SBATCH --container-writable
#SBATCH --container-mounts="/storage/DSH/projects/camel_nki_uu:/camel_nki_uu_mount,/mnt/md0/data:/mnt_md0_data"
#SBATCH --container-image="/storage/DSH/projects/camel_nki_uu/enroot_images/base_pytorch_camel.sqsh"
#SBATCH --output="/storage/DSH/projects/camel_nki_uu/slurm_outputs/download_TCGA_TGCT_1T_%j.out"
#SBATCH --error="/storage/DSH/projects/camel_nki_uu/slurm_outputs/download_TCGA_TGCT_1T_%j.err"


echo "starting download in NVMe $(hostname) of TCGA data TGCT-THCA-UCEC_1.89TB on:"
date

echo "current working directory: "
pwd


# create directory to download data in fast NVMe
mkdir -p /mnt_md0_data/frignanese/CAMEL/wsi/TGCT_THCA_UCEC/raw

# download the manifest
./gdc-client download -m /camel_nki_uu_mount/data/wsi/download_manifests/gdc_manifest.2025-05-22.155945_TGCT-THCA-UCEC_1.89TB.txt -d /mnt_md0_data/frignanese/CAMEL/wsi/TGCT_THCA_UCEC/raw --debug --log-file /camel_nki_uu_mount/data/wsi/download_manifests/logfile-TGCT_THCA_UCEC-1.89TB.txt

echo "ending download TCGA data on:"
date
