#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gpus-per-task=1
#SBATCH --time=120:00:00
#SBATCH --mem=80G
#SBATCH --qos=normal
#SBATCH --partition=h200
#SBATCH --nodelist=euler
#SBATCH --job-name="learning_curves"
#SBATCH --container-writable
#SBATCH --container-mounts="/storage/DSH/projects/camel_nki_uu:/camel_nki_uu_mount,/public_datasets/PublicDatasets/digital_pathology/TCGA/embeddings:/tcga_embeddings,/mnt/md0/data:/mnt_md0_data"
#SBATCH --container-image="/storage/DSH/projects/camel_nki_uu/enroot_images/base_pytorch_camel.sqsh"
#SBATCH --output="/storage/DSH/projects/camel_nki_uu/slurm_outputs/Exp04_learning_curves-%A_%a.out"
#SBATCH --error="/storage/DSH/projects/camel_nki_uu/slurm_outputs/Exp04_learning_curves-%A_%a.err"
#SBATCH --export=ALL
# =============================================================================
# Few-shot learning curves on the target cohorts (src/learning_curves.py)
#   C-index vs number of labelled target patients x censoring, for every
#   model x training strategy in COMBOS and every target in TARGETS_ALL. Grid, checkpoints and
#   protocol are in src/camel/configs/Exp04_LearningCurves/learning_curves_{full,meta}.yaml (LC_GRID=full|meta).
#
# Ways to submit:
#   1) recommended: bash submit_learning_curves.sh   (array + dependent collect job)
#      = one (model x strategy x target) per array task, in parallel:
#        JID=$(sbatch --parsable --array=0-44%4 run_learning_curves.sh)       # 9 combos x 5 targets
#        sbatch --dependency=afterany:${JID} --export=ALL,LC_MODE=collect run_learning_curves.sh
#      task id -> combo = id / n_targets, target = id % n_targets
#      Print the id -> (model, strategy, target) map and the array range (no GPU / container needed):
#        LC_MODE=list bash run_learning_curves.sh
#   2) everything in one job (all combos x targets one after the other, then the tables):
#        sbatch run_learning_curves.sh
#   3) tables only (e.g. after adding results):
#        LC_MODE=collect sbatch run_learning_curves.sh
#
# Resuming: cells that are done (cell.json status done + results/test_results.pkl) or infeasible are skipped, so a killed / timed-out
# job can simply be re-submitted with the same array range (finished tasks exit after the dry run).
#
# Retry in a fresh process: a shared-memory (DataLoader) or CUDA failure leaves the Python process
# broken, and every later cell of that process then fails too (FileNotFoundError / CUBLAS errors in
# lc_status.csv). After each attempt the task re-counts the cells still to run and, if any are left,
# starts a NEW python process (fresh CUDA context, fresh worker pool), up to MAX_ATTEMPTS times.
# Deterministic failures (e.g. GPU OOM on n = all for TCGA-BRCA) stay `error` after MAX_ATTEMPTS.
# W&B is not used.
# =============================================================================

set -Eeuo pipefail

# =============================================================================
# Experiment configuration
# =============================================================================

SRC=/camel_nki_uu_mount/CAMEL/src
# Grid file: LC_GRID=full -> full fine-tuning, n in {8,...,128} x rho in {natural, 0.1, 0.3, 0.5, 0.7} (Fig. 2)
#            LC_GRID=meta -> K-step adaptation, n in {8, 32, 128} x rho = 0.3 (Fig. 2a, Table 7)
# Both grids write to the same output_dir; finished cells are skipped, so runs can be resumed.
LC_GRID="${LC_GRID:-full}"
GRID="$SRC/camel/configs/Exp04_LearningCurves/learning_curves_${LC_GRID}.yaml"     # grid, checkpoints, protocol, output_dir

LC_MODE="${LC_MODE:-run}"                                 # run | collect | list
MAX_ATTEMPTS="${MAX_ATTEMPTS:-3}"                         # python processes per task (fresh process per retry)

# model | training strategy  (must exist under `runs:` in the grid file, with config + checkpoint)
# Fig. 2 shows RNA, WSI and MM; DL has no K-step protocol (K-step reuses the Reptile inner loop of PFL / MeL models).
case "$LC_GRID" in
  full) COMBOS=("WSI_only|direct" "WSI_only|pretrain" "WSI_only|meta"
                "RNA_only|direct" "RNA_only|pretrain" "RNA_only|meta"
                "MM|direct"       "MM|pretrain"       "MM|meta") ;;
  meta) COMBOS=("WSI_only|pretrain" "WSI_only|meta"
                "RNA_only|pretrain" "RNA_only|meta"
                "MM|pretrain"       "MM|meta") ;;
  *)    echo "LC_GRID must be 'full' or 'meta' (got '$LC_GRID')" >&2; exit 2 ;;
esac

# Target cohorts, one array task per (combo, target). Must be listed under `targets:` in the grid file.
TARGETS_ALL=("TCGA-BRCA" "TCGA-LUAD" "TCGA-KIRC" "TCGA-HNSC" "TCGA-BLCA")

# Optional override of the grid file (leave empty to use the grid file values)
ADAPT_METHODS=()              # e.g. ("head" "lp_ft")

METHOD_ARGS=()
[[ ${#ADAPT_METHODS[@]} -gt 0 ]] && METHOD_ARGS+=(--adapt_methods "${ADAPT_METHODS[@]}")

N_COMBOS=${#COMBOS[@]}
N_TARGETS=${#TARGETS_ALL[@]}
N_TASKS=$(( N_COMBOS * N_TARGETS ))

if [[ "$LC_MODE" == "list" ]]; then          # login node: task map, no environment setup
    for (( i = 0; i < N_TASKS; i++ )); do
        echo "$i  ${COMBOS[$(( i / N_TARGETS ))]}|${TARGETS_ALL[$(( i % N_TARGETS ))]}"
    done
    echo "array range: 0-$(( N_TASKS - 1 ))"
    exit 0
fi

# =============================================================================
# Environment
# =============================================================================

#source /opt/conda/etc/profile.d/conda.sh
#conda activate base

export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="/camel_nki_uu_mount/CAMEL/src:/camel_nki_uu_mount/MIL-Lab${PYTHONPATH:+:$PYTHONPATH}"

cd /camel_nki_uu_mount/CAMEL

echo "============================================================"
echo "Environment"
echo "============================================================"
echo "Host: $(hostname)"
echo "Date: $(date)"
echo "Job ID: ${SLURM_JOB_ID:-not-set} | Array task: ${SLURM_ARRAY_TASK_ID:-none}"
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


# =============================================================================
# Run
# =============================================================================

cells_left () {   # $1 = model, $2 = strategy, $3 = target -> number of cells without results
    # Fails (instead of silently returning 0) if the dry run crashes or the (model, strategy, target)
    # is not in the grid file / has no config or checkpoint, so a broken setup cannot look "finished".
    local out counts
    if ! out=$(python3 "$SRC/learning_curves.py" run --grid "$GRID" --models "$1" --strategies "$2" --targets "$3" \
                   --dry_run ${METHOD_ARGS[@]+"${METHOD_ARGS[@]}"} 2>&1); then
        echo "!!! dry run failed for $1 | $2 | $3:" >&2; echo "$out" >&2; return 1
    fi
    counts=$(echo "$out" | { grep -oE '[0-9]+ cells to run' || true; })
    if [[ -z "$counts" ]]; then
        echo "!!! $1 | $2 | $3 not run by the grid file (missing under runs:/targets:, or config/checkpoint not set):" >&2
        echo "$out" >&2; return 1
    fi
    echo "$counts" | awk '{s += $1} END {print s + 0}'
}

run_task () {   # $1 = "MODEL|STRATEGY", $2 = target
    local MODEL STRATEGY TARGET LEFT attempt rc
    IFS='|' read -r MODEL STRATEGY <<< "$1"
    TARGET="$2"
    echo "===================================================================="
    echo "=== ${MODEL} | ${STRATEGY} | ${TARGET} | $(date)"
    echo "===================================================================="
    for (( attempt = 1; attempt <= MAX_ATTEMPTS; attempt++ )); do
        LEFT=$(cells_left "$MODEL" "$STRATEGY" "$TARGET") || return 1
        echo "--- attempt ${attempt}/${MAX_ATTEMPTS}: ${LEFT} cells to run | $(date)"
        (( LEFT == 0 )) && break
        rc=0
        python3 "$SRC/learning_curves.py" run --grid "$GRID" \
            --models "$MODEL" --strategies "$STRATEGY" --targets "$TARGET" \
            --no_collect ${METHOD_ARGS[@]+"${METHOD_ARGS[@]}"} || rc=$?
        (( rc != 0 )) && echo "!!! ${MODEL} | ${STRATEGY} | ${TARGET}: python exited with ${rc}"
    done
    LEFT=$(cells_left "$MODEL" "$STRATEGY" "$TARGET") || return 1
    echo "=== Finished ${MODEL} | ${STRATEGY} | ${TARGET} | ${LEFT} cells still without results | $(date)"
}

echo
echo "Learning curves on $(hostname) | mode: ${LC_MODE} | grid: ${GRID}"
echo "/dev/shm: $(df -h /dev/shm 2>/dev/null | awk 'NR == 2 {print $4 " free of " $2}')"
date

if [[ "$LC_MODE" == "collect" ]]; then
    python3 "$SRC/learning_curves.py" collect --grid "$GRID"

elif [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    # one (model x strategy x target) per array task; tables are built by the dependent collect job
    if (( SLURM_ARRAY_TASK_ID >= N_TASKS )); then
        echo "Array index ${SLURM_ARRAY_TASK_ID} out of range (0-$(( N_TASKS - 1 )))"; exit 1
    fi
    run_task "${COMBOS[$(( SLURM_ARRAY_TASK_ID / N_TARGETS ))]}" \
             "${TARGETS_ALL[$(( SLURM_ARRAY_TASK_ID % N_TARGETS ))]}"

else
    # single job: every combo x target one after the other, then the tables
    for C in "${COMBOS[@]}"; do
        for T in "${TARGETS_ALL[@]}"; do
            run_task "$C" "$T" || echo "!!! ${C} | ${T}: skipped (see the error above)"
        done
    done
    python3 "$SRC/learning_curves.py" collect --grid "$GRID"
fi

echo "All learning-curve experiments completed."
date