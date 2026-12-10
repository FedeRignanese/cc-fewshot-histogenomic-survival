#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:0
#SBATCH --partition=l40s
#SBATCH --nodelist=maryam
#SBATCH --mem=12G
#SBATCH --qos=normal
#SBATCH --job-name="downSARC_4T_nvme"
#SBATCH --time=120:00:00
#SBATCH --container-writable
#SBATCH --container-mounts="/storage/DSH/projects/camel_nki_uu:/camel_nki_uu_mount,/mnt/md0/data:/mnt_md0_data"
#SBATCH --container-image="/storage/DSH/projects/camel_nki_uu/enroot_images/base_pytorch_camel.sqsh"
#SBATCH --output="/storage/DSH/projects/camel_nki_uu/slurm_outputs/download_TCGA_SARC_4T_%j.out"
#SBATCH --error="/storage/DSH/projects/camel_nki_uu/slurm_outputs/download_TCGA_SARC_4T_%j.err"


echo "starting download in NVMe (maryam) of TCGA data SARC-LUSC-SKCM-COAD-BLCA-PRAD-STAD-LIHC-KIRP-CESC_4.86TB on:"
date

echo "current working directory: "
pwd


# create directory to download data in fast NVMe
mkdir -p /mnt_md0_data/frignanese/CAMEL/wsi/SARC_LUSC_SKCM_COAD_BLCA_PRAD_STAD_LIHC_KIRP_CESC/raw

# download the manifest
./gdc-client download -m /camel_nki_uu_mount/data/wsi/download_manifests/gdc_manifest.2025-05-22.203442_SARC-LUSC-SKCM-COAD-BLCA-PRAD-STAD-LIHC-KIRP-CESC_4.86TB.txt -d /mnt_md0_data/frignanese/CAMEL/wsi/SARC_LUSC_SKCM_COAD_BLCA_PRAD_STAD_LIHC_KIRP_CESC/raw --debug --log-file /camel_nki_uu_mount/data/wsi/download_manifests/logfile-SARC_LUSC_SKCM_COAD_BLCA_PRAD_STAD_LIHC_KIRP_CESC-4.86TB.txt
                    
echo "ending download TCGA data on:"
date
