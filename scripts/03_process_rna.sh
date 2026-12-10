#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-task=0
#SBATCH --time=120:00:00
#SBATCH --mem=128G
#SBATCH --partition=l40s
#SBATCH --qos=normal
#SBATCH --nodelist=maryam
#SBATCH --job-name="rna_processing"
#SBATCH --container-writable
#SBATCH --container-mounts="/storage/DSH/projects/camel_nki_uu:/camel_nki_uu_mount"
#SBATCH --container-image="/storage/DSH/projects/camel_nki_uu/enroot_images/base_pytorch_camel.sqsh"
#SBATCH --output="/storage/DSH/projects/camel_nki_uu/slurm_outputs/03_process_rna_%j.out"
#SBATCH --error="/storage/DSH/projects/camel_nki_uu/slurm_outputs/03_process_rna_%j.err"


echo "starting RNA pre-processing:"
date

#python3 /camel_nki_uu_mount/CAMEL/src/camel/data/03_process_rna.py  \
        # --data_dir /camel_nki_uu_mount/CAMEL/data/xena/raw \
        # --cohorts BRCA OV KIRC HNSC LUAD SARC LUSC SKCM COAD BLCA PRAD STAD LIHC KIRP CESC TGCT THCA UCEC LGG GBM 


python3 /camel_nki_uu_mount/CAMEL/src/camel/data/03_process_rna.py  \
        --data_dir /camel_nki_uu_mount/data/xena/raw \
        --cohorts BRCA OV KIRC HNSC LUAD SARC LUSC SKCM COAD BLCA PRAD STAD LIHC KIRP CESC \
        --output_dir /camel_nki_uu_mount/data/xena/processed

echo "ending training on:"
date

#--cohorts BRCA OV KIRC HNSC LUAD SARC LUSC SKCM COAD BLCA PRAD STAD LIHC KIRP CESC