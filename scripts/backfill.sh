#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-task=0
#SBATCH --time=120:00:00
#SBATCH --mem=16G
#SBATCH --partition=h200
#SBATCH --nodelist=euler
#SBATCH --job-name="backfill"
#SBATCH --qos=normal
#SBATCH --container-writable
#SBATCH --container-mounts="/storage/DSH/projects/camel_nki_uu:/camel_nki_uu_mount,/public_datasets/PublicDatasets/digital_pathology/TCGA/embeddings:/tcga_embeddings,/mnt/md0/data:/mnt_md0_data"
#SBATCH --container-image="/storage/DSH/projects/camel_nki_uu/enroot_images/base_pytorch_camel.sqsh"
#SBATCH --output="/storage/DSH/projects/camel_nki_uu/slurm_outputs/backfill-%j.out"
#SBATCH --error="/storage/DSH/projects/camel_nki_uu/slurm_outputs/backfill-%j.err"


# =============================================================================
# Pinned runtime dependencies
# =============================================================================

echo
echo "Checking TorchSurv dependencies..."

if ! python - <<'PY'
from importlib.metadata import PackageNotFoundError, version

required = {
    "torchsurv": "0.1.6",
    "torchmetrics": "1.9.0",
    "lightning-utilities": "0.15.3",
}

ok = True

for package, expected in required.items():
    try:
        installed = version(package)
        print(f"{package}: {installed}")
        if installed != expected:
            print(f"Expected {expected}, found {installed}")
            ok = False
    except PackageNotFoundError:
        print(f"{package}: missing")
        ok = False

raise SystemExit(0 if ok else 1)
PY
then
    echo "Installing pinned TorchSurv dependencies..."

    cat > /tmp/camel-pip-constraints.txt <<'EOF'
torch==2.2.1
torchvision==0.17.1
torchaudio==2.2.1
torchsurv==0.1.6
torchmetrics==1.9.0
lightning-utilities==0.15.3
EOF

    python -m pip install \
        --no-cache-dir \
        --constraint /tmp/camel-pip-constraints.txt \
        torchsurv==0.1.6 \
        torchmetrics==1.9.0 \
        lightning-utilities==0.15.3
fi

python -m pip check


cd /camel_nki_uu_mount/CAMEL

export PYTHONPATH=/camel_nki_uu_mount/CAMEL/src:${PYTHONPATH:-}

/opt/conda/bin/python -c "import camel; print(camel.__file__)"

/opt/conda/bin/python -m camel.utils.backfill_bootstrap_replicates \
    /camel_nki_uu_mount/results/experiments/FixedCohorts \
    --pattern '**/MM_Contrastive/**/Exp04b/**/results/test_predictions.pkl' \
    --n_boot 500 \
    --seed 333 \
    --jobs 8

