#!/bin/bash
# =============================================================================
# Submit an experiment as ONE SLURM job array.
# Default: one array job per (model x learning method) line of RUNS, running the target cohorts one after the
# other; the jobs run in parallel.
#
#   ./submit.sh experiments/Exp04.sh --dry-run                     # print the jobs, submit nothing
#   ./submit.sh experiments/Exp04.sh                               # 12 jobs (4 models x 3 methods)
#   ./submit.sh experiments/Exp04.sh --only WSI_only MM:meta       # a model, or model:method
#   ./submit.sh experiments/Exp04.sh --only RNA_only --targets TCGA-KIRC,TCGA-LUAD
#   ./submit.sh experiments/Exp04.sh --split-targets               # one job per (model x method x target)
#   ./submit.sh experiments/Exp04.sh --max-parallel 4 -- --mem=40G # after '--': sbatch options
#
# Options
#   --only M[:METHOD] ...  keep these models / model:method pairs (several allowed)
#   --targets A,B          override TARGETS from the experiment file
#   --split-targets        one job per target instead of one job per model x method (more jobs, more parallel)
#   --max-parallel N       at most N jobs running at the same time (default 8; SLURM array throttle %N)
#   --dry-run              write and print the manifest, do not submit
#   --no-check             do not verify that configs / checkpoint folders exist (e.g. testing off-cluster)
# Adaptation recipes: ADAPT_CFG_BY_MODEL[<model>] from the experiment file (one file per modality, so that `meta`
# adaptation reproduces each modality's inner loop), else ADAPT_CFG.
# Must be RUN (./submit.sh or bash submit.sh), not sbatch-ed: it calls sbatch on run_task.sh itself.
# Writes manifests/<EXP>_<date>_<pid>.tsv (one line per array job) and passes it to run_task.sh.
# =============================================================================
set -Eeuo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HOST_PREFIX="/storage/DSH/projects/camel_nki_uu"      # same folder seen from the host ...
CONT_PREFIX="/camel_nki_uu_mount"                     # ... and from inside the container
to_container() { local p="$1"; printf '%s' "${p/#$HOST_PREFIX/$CONT_PREFIX}"; }
exists_any()   { [[ -e "$1" || -e "${1/#$CONT_PREFIX/$HOST_PREFIX}" ]]; }
trim()         { local s="$1"; s="${s#"${s%%[![:space:]]*}"}"; s="${s%"${s##*[![:space:]]}"}"; printf '%s' "$s"; }

[[ $# -ge 1 ]] || { sed -n '2,22p' "$0"; exit 2; }
EXP_FILE="$1"; shift
# shellcheck source=/dev/null
source "$EXP_FILE"

ONLY=(); MAXPAR=8; SPLIT=0; DRY=0; CHECK=1; TG_OVERRIDE=""; SB_EXTRA=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --only)          shift; while [[ $# -gt 0 && "$1" != --* ]]; do ONLY+=("$1"); shift; done ;;
        --targets)       TG_OVERRIDE="$2"; shift 2 ;;
        --split-targets) SPLIT=1; shift ;;
        --max-parallel)  MAXPAR="$2"; shift 2 ;;
        --dry-run)       DRY=1; shift ;;
        --no-check)      CHECK=0; shift ;;
        --)              shift; SB_EXTRA=("$@"); break ;;
        *)               echo "unknown option: $1" >&2; exit 2 ;;
    esac
done
if [[ -n "$TG_OVERRIDE" ]]; then IFS=',' read -ra TARGETS <<< "$TG_OVERRIDE"; fi

RESULTS="${CONT_PREFIX}/results/experiments/FixedCohorts"
mkdir -p "$HERE/manifests"
MANIFEST="$HERE/manifests/${EXP}_$(date +%Y%m%d-%H%M%S)_$$.tsv"
: > "$MANIFEST"

adapt_cfg_for() {   # adapt_cfg_for MODEL -> ADAPT_CFG_BY_MODEL[MODEL] if the experiment file defines it, else ADAPT_CFG
    if declare -p ADAPT_CFG_BY_MODEL &>/dev/null && [[ -n "${ADAPT_CFG_BY_MODEL[$1]+x}" ]]; then
        printf '%s' "${ADAPT_CFG_BY_MODEL[$1]}"
    else
        printf '%s' "$ADAPT_CFG"
    fi
}

selected() {   # selected MODEL METHOD
    [[ ${#ONLY[@]} -eq 0 ]] && return 0
    local o; for o in "${ONLY[@]}"; do [[ "$o" == "$1" || "$o" == "$1:$2" ]] && return 0; done
    return 1
}

if [[ $SPLIT -eq 1 ]]; then GROUPS_=("${TARGETS[@]}"); else GROUPS_=("$(IFS=','; echo "${TARGETS[*]}")"); fi

n=0; errors=0
for line in "${RUNS[@]}"; do
    IFS='|' read -r model method cfg ckpt extra <<< "$line"
    model=$(trim "$model"); method=$(trim "$method"); cfg=$(trim "$cfg"); ckpt=$(trim "$ckpt"); extra=$(trim "${extra:--}")
    selected "$model" "$method" || continue
    base_cfg="${CFG_DIR}/${cfg}"
    adapt_cfg="$(adapt_cfg_for "$model")"
    if [[ "$ckpt" == "-" ]]; then
        run_mode="train_test"; ck_dir="-"
    else
        run_mode="test"; ck_dir="${RESULTS}/${model}/${TASK}/${method}/${CKPT_EXP}/sweep/${ckpt}/checkpoints"
    fi
    if [[ $CHECK -eq 1 ]]; then
        if ! exists_any "$base_cfg"; then echo "MISSING config      [$model|$method]: $base_cfg" >&2; errors=$((errors+1)); fi
        if ! exists_any "$adapt_cfg"; then echo "MISSING adapt cfg   [$model|$method]: $adapt_cfg" >&2; errors=$((errors+1)); fi
        if [[ "$ck_dir" != "-" ]] && ! exists_any "$ck_dir"; then
            echo "MISSING checkpoints [$model|$method]: $ck_dir" >&2; errors=$((errors+1)); fi
    fi
    for targets in "${GROUPS_[@]}"; do          # targets: comma-separated cohorts run in turn by one job
        printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
            "$PROJECT" "$EXP" "$TASK" "$model" "$method" "$run_mode" "$base_cfg" "$ck_dir" "$targets" \
            "$adapt_cfg" "$ADAPT_METHOD" "$extra" >> "$MANIFEST"
        n=$((n+1))
    done
done

if [[ $errors -gt 0 ]]; then
    echo "$errors missing path(s): fix the experiment file or use --only to skip those runs. Nothing submitted." >&2
    rm -f "$MANIFEST"; exit 1
fi
if [[ $n -eq 0 ]]; then echo "no job selected" >&2; rm -f "$MANIFEST"; exit 1; fi

echo "manifest: $MANIFEST ($n jobs)"
awk -F'\t' '{n = split($10, p, "/"); printf "  %3d  %-15s %-9s %-11s %-32s %s\n", NR-1, $4, $5, $6, p[n], $9}' "$MANIFEST"
if [[ $DRY -eq 1 ]]; then echo "dry run: nothing submitted"; exit 0; fi

sbatch --array="0-$((n-1))%${MAXPAR}" --partition="${PARTITION:-h200}" --job-name="${EXP}" \
       ${SB_EXTRA[@]+"${SB_EXTRA[@]}"} \
       "$HERE/run_task.sh" "$(to_container "$MANIFEST")" "$(to_container "$HERE")"