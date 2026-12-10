"""
Write the per-resample bootstrap values of existing runs, so analyses read them instead of recomputing.

For every results/test_predictions.pkl under <runs_root> (written by ReptileTrainer._fixed_split_test), compute the
paired patient bootstrap of the base and adapted models (camel.training.paired_bootstrap.draw_replicates, the same
code and draws as the trainer) and save it next to the predictions as

    results/bootstrap_replicates_B<B>_seed<seed>.npz

Runs trained after the trainer change already have the file for their own adaptation.bootstrap (B, seed); this
script fills the gap for older runs, or adds another (B, seed). No model is loaded or retrained.

    # all runs, 8 processes
    PYTHONPATH=src python -m camel.utils.backfill_bootstrap_replicates /camel_nki_uu_mount/results/experiments/FixedCohorts \
        --pattern '**/Exp04/**/results/test_predictions.pkl' --n_boot 1000 --seed 333 --jobs 8

    # one SLURM array task (e.g. --array=0-19): each task takes every 20th run
    ... --shard ${SLURM_ARRAY_TASK_ID}/${SLURM_ARRAY_TASK_COUNT}

Use the same --n_boot / --seed as the analysis (results_story: adaptation_delta_ci / paired_contrasts) so the files
are found. Existing files are kept if they still match the predictions (fingerprint of the test rows); a file whose
predictions changed since is recomputed. Cost per run: B x (1 + n_episodes) x n_reps C-index calls per level
(about 2-12 min for B = 1000, 5 x 10, both levels).
"""
import argparse
import glob
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd

from camel.training.paired_bootstrap import (draw_replicates, load_replicates, replicates_filename, rows_fingerprint,
                                              save_replicates)


def status(pred_file, n_boot, seed, levels):
    """'missing', 'ok' (file present and matching the predictions) or 'stale' (file present but made from other
    predictions or without one of the requested levels)."""
    f = os.path.join(os.path.dirname(pred_file), replicates_filename(n_boot, seed))
    if not os.path.exists(f):
        return "missing"
    try:
        raw = load_replicates(f)
    except Exception:
        return "stale"
    if any(lv not in raw["levels"] for lv in levels):
        return "stale"
    preds = pd.read_pickle(pred_file)
    return "ok" if all(raw[lv]["fingerprint"] == rows_fingerprint(preds, lv, n_boot, seed) for lv in levels) else "stale"


def backfill_one(pred_file, n_boot, seed, levels):
    """Compute and write the replicate file of one run. Returns (pred_file, seconds)."""
    import torch
    torch.set_num_threads(1)                      # one process per run: avoid oversubscribing the cores
    t0 = time.time()
    preds = pd.read_pickle(pred_file)
    raw = draw_replicates(preds, n_boot=n_boot, seed=seed, levels=levels)
    save_replicates(os.path.join(os.path.dirname(pred_file), replicates_filename(n_boot, seed)), raw)
    return pred_file, time.time() - t0


def bf_status_needed(pred_file, a):
    """True if the run still needs its file (used after a failed parallel start)."""
    return a.overwrite or status(pred_file, a.n_boot, a.seed, a.levels) != "ok"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs_root")
    ap.add_argument("--pattern", default="**/results/test_predictions.pkl", help="glob relative to runs_root")
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=333)
    ap.add_argument("--levels", nargs="+", default=["slide", "patient"], choices=["slide", "patient"])
    ap.add_argument("--jobs", type=int, default=1, help="parallel processes (one run each)")
    ap.add_argument("--shard", default="0/1", help="i/n: process every n-th run starting at i (SLURM arrays)")
    ap.add_argument("--overwrite", action="store_true", help="recompute even if a matching file exists")
    ap.add_argument("--dry_run", action="store_true", help="only list what would be computed")
    a = ap.parse_args(argv)

    i, n = map(int, a.shard.split("/"))
    files = sorted(glob.glob(os.path.join(a.runs_root, a.pattern), recursive=True))[i::n]
    todo, n_ok, n_stale = [], 0, 0
    for f in files:
        st = "missing" if a.overwrite else status(f, a.n_boot, a.seed, a.levels)
        n_ok += st == "ok"; n_stale += st == "stale"
        if st != "ok":
            todo.append(f)
    print(f"{len(files)} runs in shard {a.shard}: {n_ok} up to date, {len(todo)} to compute "
          f"({n_stale} stale) | B = {a.n_boot}, seed = {a.seed}, levels = {a.levels}", flush=True)
    if a.dry_run or not todo:
        for f in todo:
            print("  would compute:", os.path.relpath(f, a.runs_root))
        return todo

    t0 = time.time()
    jobs = a.jobs
    if jobs > 1:
        try:
            with ProcessPoolExecutor(jobs) as ex:
                futs = [ex.submit(backfill_one, f, a.n_boot, a.seed, a.levels) for f in todo]
                for k, fut in enumerate(as_completed(futs), 1):
                    f, dt = fut.result()
                    print(f"  [{k}/{len(todo)}] {os.path.relpath(f, a.runs_root)}: {dt:.0f} s", flush=True)
        except (PermissionError, NotImplementedError, OSError) as e:   # e.g. sandboxes without process pools
            print(f"  process pool unavailable ({e}); running sequentially", flush=True)
            jobs = 1
            todo_left = [f for f in todo if bf_status_needed(f, a)]
            todo = todo_left
    if jobs == 1:
        for k, f in enumerate(todo, 1):
            _, dt = backfill_one(f, a.n_boot, a.seed, a.levels)
            print(f"  [{k}/{len(todo)}] {os.path.relpath(f, a.runs_root)}: {dt:.0f} s", flush=True)
    print(f"done: {len(todo)} files in {(time.time() - t0) / 60:.1f} min", flush=True)
    return todo


if __name__ == "__main__":
    main()
