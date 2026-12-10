#!/bin/bash
# check_wsi_nodes.sh — check, on each node, that the node-local WSI embedding copy (/mnt/md0) is complete.
# Submits one short CPU job per node; each writes missing_wsi_<node>.csv to the slurm_outputs folder.
#
# usage (login node):  bash check_wsi_nodes.sh                       # default node list below
#                      bash check_wsi_nodes.sh h200:euler l40s:fermi
# Then: only use nodes that report "OK" in NODES=... for submit_all.sh, or re-copy the listed
# files to the incomplete node (rsync -av --ignore-existing <source_dir>/ /mnt/md0/data/frignanese/CAMEL/wsi_embeddings/).
set -euo pipefail
NODES_TO_CHECK=("$@"); [[ ${#NODES_TO_CHECK[@]} -gt 0 ]] || NODES_TO_CHECK=(h200:euler h100:gauss l40s:maryam l40s:fermi)

OUT=/storage/DSH/projects/camel_nki_uu/slurm_outputs
EMB=trident_processed/20x_512px_0px_overlap/features_conch_v15
CMD="cd /camel_nki_uu_mount/CAMEL && PYTHONPATH=/camel_nki_uu_mount/CAMEL/src python3 -m camel.data.check_wsi_embeddings \
 --index /camel_nki_uu_mount/data/full_slid_table_surv_class.csv \
 --paths /camel_nki_uu_mount/data/wsi/04b_master_wsi_clin_metadata_NVMe.csv \
 --source_dirs /tcga_embeddings/BRCA-OV-KIRK-HNSC-LUAD/$EMB /tcga_embeddings/SARC-LUSC-SKCM-COAD-BLCA-PRAD-STAD-LIHC-KIRP-CESC/$EMB \
 --out /camel_nki_uu_mount/slurm_outputs/missing_wsi_\$(hostname).csv; true"

for spec in "${NODES_TO_CHECK[@]}"; do
    part=${spec%%:*}; node=${spec#*:}
    sbatch --parsable --job-name="wsi_check_${node}" --partition="$part" --nodelist="$node" \
        --ntasks=1 --cpus-per-task=2 --mem=8G --time=00:30:00 --qos=normal \
        --container-mounts="/storage/DSH/projects/camel_nki_uu:/camel_nki_uu_mount,/public_datasets/PublicDatasets/digital_pathology/TCGA/embeddings:/tcga_embeddings,/mnt/md0/data:/mnt_md0_data" \
        --container-image="/storage/DSH/projects/camel_nki_uu/enroot_images/base_pytorch_camel.sqsh" \
        --output="$OUT/wsi_check_${node}-%j.out" --wrap="$CMD" | sed "s/^/submitted check on ${node}: job /"
done
echo "Results: $OUT/wsi_check_<node>-<job>.out (summary) and $OUT/missing_wsi_<node>.csv (list, only if files are missing)"
