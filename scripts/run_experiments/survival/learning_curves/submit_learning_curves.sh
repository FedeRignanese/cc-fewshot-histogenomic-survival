#!/bin/bash
# Run on the login node:  bash submit_learning_curves.sh
#
# Submits ONLY the array tasks (model x strategy x target) that still have cells without results and are
# not already in the queue, so the job array stays small (Slurm counts every array task towards the
# QOS submit limit, QOSMaxSubmitJobPerUserLimit). Safe to re-run at any time: finished and queued tasks
# are left out, so nothing is submitted twice.
#
#   LC_GRID=full bash submit_learning_curves.sh      # full fine-tuning grid (default); LC_GRID=meta: K-step grid
#   bash submit_learning_curves.sh                   # submit every task that still has work
#   MAX_SUBMIT=10 bash submit_learning_curves.sh     # at most 10 array tasks per batch (QOS limit)
#   DRY=1 bash submit_learning_curves.sh             # only show what would be submitted
#   CONCURRENT=6 bash submit_learning_curves.sh      # array tasks running at the same time (default 4)
#   AUTO_RESUME=0 bash submit_learning_curves.sh     # one batch only, no automatic resubmission
#
# AUTO-RESUME (default on). On euler the container of every running job is wiped at ~01:00 UTC on Sundays
# and on the 1st of the month (/opt/conda/bin/python3, the /camel_nki_uu_mount mounts and /dev/shm vanish),
# so the tasks running at that moment die. Finished cells are kept, so the fix is a NEW job: each batch is
# followed by a small CPU job (name lc_resume, no container) that starts when the batch has ended (afterany)
# and runs this script again -> it submits whatever is still missing (also the tasks held back by
# MAX_SUBMIT) plus a new lc_resume job. When nothing is left it submits the collect job (tables).
# At most MAX_ROUNDS batches (default 8), so cells that fail every time cannot loop forever.
#   stop the chain:      scancel -u $USER -n lc_resume_full   (or lc_resume_meta)
#   resume-job logs:     /storage/DSH/projects/camel_nki_uu/slurm_outputs/lc_resume-<jobid>.out
#
# Rebuild the tables any time with:
#   LC_MODE=collect sbatch scripts/run_experiments/survival/learning_curves/run_learning_curves.sh
set -euo pipefail
SELF=/storage/DSH/projects/camel_nki_uu/CAMEL/scripts/run_experiments/survival/learning_curves/$(basename "${BASH_SOURCE[0]}")   # this script (re-run by lc_resume)
cd /storage/DSH/projects/camel_nki_uu/CAMEL

LC=scripts/run_experiments/survival/learning_curves/run_learning_curves.sh
LC_GRID="${LC_GRID:-full}"                # full | meta  (passed on to run_learning_curves.sh and the resume jobs)
export LC_GRID
GRID_FILE=src/camel/configs/Exp04_LearningCurves/learning_curves_${LC_GRID}.yaml
[[ -f "$GRID_FILE" ]] || { echo "grid file not found: $GRID_FILE (LC_GRID=full|meta)"; exit 2; }
CONCURRENT="${CONCURRENT:-5}"
MAX_SUBMIT="${MAX_SUBMIT:-0}"            # 0 = no cap
DRY="${DRY:-0}"
JOB_NAME="lc_${LC_GRID}"                 # one job name per grid, so the two grids can be queued together
MOUNT_FROM=/camel_nki_uu_mount           # container path used in the grid file ...
MOUNT_TO=/storage/DSH/projects/camel_nki_uu   # ... and the same folder on the login node
AUTO_RESUME="${AUTO_RESUME:-1}"
LC_ROUND="${LC_ROUND:-1}"                 # batch number (set by the lc_resume jobs)
MAX_ROUNDS="${MAX_ROUNDS:-8}"
RESUME_PARTITION="${RESUME_PARTITION:-cpu}"   # partition for the small lc_resume job (no GPU, no container)
LOG_DIR=/storage/DSH/projects/camel_nki_uu/slurm_outputs
echo "grid ${LC_GRID} | round ${LC_ROUND}/${MAX_ROUNDS} | $(date -u)"

# id -> model|strategy|target (from run_learning_curves.sh, so COMBOS / TARGETS_ALL stay the single source)
MAP=$(LC_MODE=list bash "$LC" | grep -E '^[0-9]+ ')

# array task ids of this experiment already pending / running (one line per array element)
QUEUED=$(squeue -u "$USER" -h -r -n "$JOB_NAME" -o "%K" 2>/dev/null | grep -E '^[0-9]+$' | sort -n | tr '\n' ' ' || true)

# tasks with cells still to run = cell.json status not done (with results/test_results.pkl) and not infeasible
TODO=$(LC_MAP="$MAP" LC_QUEUED="$QUEUED" python3 - "$GRID_FILE" "$MOUNT_FROM" "$MOUNT_TO" <<'PY'
import json, os, re, sys
from pathlib import Path

grid_file, mount_from, mount_to = sys.argv[1:4]
txt = Path(grid_file).read_text()

def flow_list(key):                      # e.g. "episode_sizes: [8, 16, 32] #, all]" -> ['8', '16', '32']
    m = re.search(r"^%s:\s*\[([^\]]*)\]" % key, txt, re.M)
    if not m:
        sys.exit("cannot read '%s: [...]' from %s" % (key, grid_file))
    return [v.strip() for v in m.group(1).split(",") if v.strip()]

out_dir = re.search(r"^output_dir:\s*(\S+)", txt, re.M).group(1).replace(mount_from, mount_to, 1)
methods = flow_list("adapt_methods")
sizes = flow_list("episode_sizes")
uncs = flow_list("uncensored_ratios")

def n_label(s):  return "all" if s == "all" else "%03d" % int(s)
def u_label(u):  return "natural" if u in ("natural", "None", "null") else "%.2f" % float(u)
cells = [(m, n_label(s), u_label(u)) for m in methods for s in sizes for u in uncs
         if not (s == "all" and u_label(u) != "natural")]

def finished(d):
    try:
        st = json.loads((d / "cell.json").read_text()).get("status")
    except (OSError, ValueError):
        return False
    return st == "infeasible" or (st == "done" and (d / "results" / "test_results.pkl").exists())

queued = set(os.environ.get("LC_QUEUED", "").split())
for line in os.environ["LC_MAP"].splitlines():
    tid, combo = line.split()
    model, strategy, target = combo.split("|")
    run_dir = Path(out_dir) / model / strategy / target
    left = sum(not finished(run_dir / m / ("n%s_unc%s" % (n, u))) for m, n, u in cells)
    state = "queued" if tid in queued else ("todo" if left else "complete")
    print(tid, combo, left, len(cells), state)
PY
)

printf "%-4s %-36s %s\n" id "model|strategy|target" "cells left / state"
echo "$TODO" | awk '{printf "%-4s %-36s %3d/%d  %s\n", $1, $2, $3, $4, $5}'

IDS=($(echo "$TODO" | awk '$5 == "todo" {print $1}'))
N_QUEUED=$(echo "$TODO" | awk '$5 == "queued" {n++} END {print n + 0}')
echo
echo "tasks with work: ${#IDS[@]} to submit, ${N_QUEUED} already queued"

submit_collect () {   # $1 = optional dependency job id
    local dep=()
    [[ -n "${1:-}" ]] && dep=(--dependency=afterany:$1)
    if [[ "$DRY" == "1" ]]; then echo "[DRY] sbatch ${dep[*]:-} --export=ALL,LC_MODE=collect $LC"; return; fi
    sbatch ${dep[@]+"${dep[@]}"} --export=ALL,LC_MODE=collect "$LC"
}

submit_resume () {    # $1 = array job id: re-run this script once that array has ended
    local cmd="for v in \$(compgen -v SLURM_) \$(compgen -v SBATCH_); do unset \$v; done; bash '$SELF'"
    if [[ "$DRY" == "1" ]]; then echo "[DRY] sbatch --dependency=afterany:$1 -J lc_resume_${LC_GRID} -p $RESUME_PARTITION ... (round $(( LC_ROUND + 1 )))"; return; fi
    sbatch --parsable --dependency=afterany:"$1" --job-name="lc_resume_${LC_GRID}" --partition="$RESUME_PARTITION" \
           --ntasks=1 --cpus-per-task=1 --mem=2G --time=00:30:00 \
           --output="$LOG_DIR/lc_resume-%j.out" --error="$LOG_DIR/lc_resume-%j.out" \
           --export=ALL,LC_GRID=$LC_GRID,LC_ROUND=$(( LC_ROUND + 1 )),MAX_ROUNDS=$MAX_ROUNDS,MAX_SUBMIT=$MAX_SUBMIT,CONCURRENT=$CONCURRENT,AUTO_RESUME=1,RESUME_PARTITION=$RESUME_PARTITION,DRY=0 \
           --wrap="$cmd" | sed 's/^/resume job: /'
}

if (( ${#IDS[@]} == 0 )); then
    echo "Nothing to submit."
    if (( N_QUEUED == 0 )); then
        if (( LC_ROUND > 1 )); then
            echo "All cells done -> building the tables"; submit_collect
        else
            echo "All cells done -> build the tables:  LC_MODE=collect sbatch $LC"
        fi
    fi
    exit 0
fi

if (( LC_ROUND > MAX_ROUNDS )); then
    echo "!!! ${#IDS[@]} task(s) still have cells without results after ${MAX_ROUNDS} rounds: not resubmitting."
    echo "    check the cell.json messages, then run this script again by hand (round counter restarts at 1)."
    (( N_QUEUED == 0 )) && submit_collect
    exit 1
fi

if (( MAX_SUBMIT == 0 )); then   # auto: stay under the QOS submit cap
    CAP=$(sacctmgr -nP show qos normal format=maxsubmitpu 2>/dev/null | head -1)
    INUSE=$(squeue -u "$USER" -r -h 2>/dev/null | wc -l)
    if [[ "$CAP" =~ ^[0-9]+$ ]]; then
        MAX_SUBMIT=$(( CAP - INUSE - 1 ))
        (( MAX_SUBMIT < 1 )) && { echo "no free submit slots (cap $CAP, in use $INUSE)"; exit 1; }
        echo "auto MAX_SUBMIT=$MAX_SUBMIT (cap $CAP, in use $INUSE)"
    fi
fi

NOW=("${IDS[@]}")
if (( MAX_SUBMIT > 0 && ${#IDS[@]} > MAX_SUBMIT )); then
    NOW=("${IDS[@]:0:MAX_SUBMIT}")
fi
LIST=$(IFS=,; echo "${NOW[*]}")
LAST_BATCH=$(( ${#NOW[@]} == ${#IDS[@]} ))

echo "submitting ${#NOW[@]} task(s): ${LIST}  (${CONCURRENT} at a time)"
if [[ "$DRY" == "1" ]]; then
    echo "[DRY] sbatch --job-name=$JOB_NAME --array=${LIST}%${CONCURRENT} $LC"
    if [[ "$AUTO_RESUME" == "1" ]]; then submit_resume "<JID>"; elif (( LAST_BATCH )); then submit_collect "<JID>"; fi
    exit 0
fi

JID=$(sbatch --parsable --job-name="$JOB_NAME" --array="${LIST}%${CONCURRENT}" "$LC")
JID=${JID%%;*}
echo "array job: $JID"
if [[ "$AUTO_RESUME" == "1" ]]; then
    submit_resume "$JID"          # resubmits what is still missing after this batch, then builds the tables
    (( LAST_BATCH )) || echo "$(( ${#IDS[@]} - ${#NOW[@]} )) task(s) held back by MAX_SUBMIT=${MAX_SUBMIT}: the resume job submits them"
elif (( LAST_BATCH )); then
    submit_collect "$JID"
else
    echo "$(( ${#IDS[@]} - ${#NOW[@]} )) task(s) not submitted yet (MAX_SUBMIT=${MAX_SUBMIT}):"
    echo "  re-run this script when queue slots are free; finished and queued tasks are skipped."
fi
