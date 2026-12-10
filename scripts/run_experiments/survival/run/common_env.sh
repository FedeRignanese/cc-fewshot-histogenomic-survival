#!/bin/bash
# Shared runtime environment for every CAMEL job (sourced by run_task.sh inside the container).
# Edit here once instead of in every run script.

export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="/camel_nki_uu_mount/CAMEL/src:/camel_nki_uu_mount/MIL-Lab${PYTHONPATH:+:$PYTHONPATH}"

# Do not store the W&B key in this script.
: "${WANDB_API_KEY:?export WANDB_API_KEY in ~/.bashrc}"

cd /camel_nki_uu_mount/CAMEL

echo "============================================================"
echo "Environment"
echo "============================================================"
echo "Host: $(hostname)"
echo "Date: $(date)"
echo "Job ID: ${SLURM_JOB_ID:-not-set}"
echo "CONDA_DEFAULT_ENV=${CONDA_DEFAULT_ENV:-not-set}"
echo "Python: $(which python)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-not-set}"
echo "SLURM_GPUS_PER_TASK=${SLURM_GPUS_PER_TASK:-not-set}"

python -m pip --version
nvidia-smi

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
