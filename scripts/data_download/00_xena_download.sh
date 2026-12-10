#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-task=0
#SBATCH --time=120:00:00
#SBATCH --mem=8G
#SBATCH --partition=l40s
#SBATCH --qos=normal
#SBATCH --nodelist=maryam
#SBATCH --job-name="xena_download"
#SBATCH --container-writable
#SBATCH --container-mounts="/storage/DSH/projects/camel_nki_uu:/camel_nki_uu_mount"
#SBATCH --container-image="/storage/DSH/projects/camel_nki_uu/enroot_images/base_pytorch_camel.sqsh"
#SBATCH --output="/storage/DSH/projects/camel_nki_uu/slurm_outputs/00_xena_download_%j.out"
#SBATCH --error="/storage/DSH/projects/camel_nki_uu/slurm_outputs/00_xena_download_%j.err"

cd ../camel_nki_uu_mount/CAMEL/src/camel


echo "starting xena download:"
date

python3 /camel_nki_uu_mount/CAMEL/src/camel/data/00_xena_download.py  \
        --output_dir /camel_nki_uu_mount/CAMEL/data/xena/raw \
        --cohorts BRCA OV KIRC HNSC LUAD SARC LUSC SKCM COAD BLCA PRAD STAD LIHC KIRP CESC TGCT THCA UCEC LGG GBM \
        --modalities clinical RNAseq 


echo "ending training on:"