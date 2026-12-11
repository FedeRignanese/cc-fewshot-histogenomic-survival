"""
Export the patient-level partitions, target splits and support sets used in the paper.

Everything is regenerated with the project's own code and seeds (ExperimentRunner._source_val_split,
ReptileTrainer._split_target, ReptileTrainer._sample_patients_from_pool), exactly as in a test run:
split r uses seed + r, and its support sets come from a generator seeded with seed + r.
If --results is given, the regenerated lists are checked against the patient IDs stored by the
experiments themselves (results/test_results.pkl: test_patient_ids, episode_patient_ids).

Outputs (in --out):
  cohort_patients.csv  patient_id, cohort, role, n_slides, slide_ids, rna_sample_id       (Table 2)
  source_split.csv     patient_id, cohort, set (train / val)                               (model selection)
  target_splits.csv    target, split, patient_id, set (train / test)                       (5 splits per target)
  support_sets.csv     target, split, support_set, n, rho_label, rho, n_events, patient_ids (';'-separated)
  hashes.csv           target, n, rho_label, split_hash, episodes_hash  (same definition as learning_curves.py)
  verification.csv     one row per results file: stored vs regenerated splits / support sets

Usage: sbatch scripts/export_splits.sh   (CPU only, a few minutes), or inside the container from the repository root:
  export PYTHONPATH=$PWD/src:/camel_nki_uu_mount/MIL-Lab
  python scripts/export_splits.py --out splits \\
      --config src/camel/configs/Exp04/Exp04_MM_best_pretrain_likely-sweep-3_config.yaml \\
      --adapt_config src/camel/configs/Exp04/Exp04_adapt_methods.yaml \\
      --grid src/camel/configs/Exp04_LearningCurves/learning_curves_full.yaml \\
             src/camel/configs/Exp04_LearningCurves/learning_curves_meta.yaml \\
      --results /camel_nki_uu_mount/results/experiments/FixedCohorts
"""
import argparse
import hashlib
import json
import logging
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import yaml

from camel.experiment_runner_wandb import ExperimentRunner
from camel.training.metatrainer import ReptileTrainer

TARGETS = ["TCGA-BLCA", "TCGA-BRCA", "TCGA-HNSC", "TCGA-KIRC", "TCGA-LUAD"]
RNA_ID_COLS = ["rna", "rna_sample_id", "sample_id"]          # first one present in the index table is exported


def _hash(obj) -> str:
    """Same as learning_curves._hash (md5 of the sorted JSON, 8 characters)."""
    return hashlib.md5(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:8]


def _load_yaml(path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _rho_label(rho) -> str:
    return "natural" if rho == "natural" else f"{float(rho):.2f}"


def protocols(adapt_cfg: dict, grid_paths: list) -> list:
    """(n, rho) settings to export: the main protocol (adapt config) + every learning-curve grid cell."""
    fs = adapt_cfg["protocol_params"]["fixed_split"]
    assert fs["uncensored_ratio"] is not None, "main protocol must set uncensored_ratio (paper: 0.3)"
    out = [(int(fs["episode_size"]), float(fs["uncensored_ratio"]))]
    for g in map(_load_yaml, grid_paths):
        for size in g["episode_sizes"]:
            if str(size) == "all":                             # n = all is the whole training split: nothing to sample
                continue
            for unc in g["uncensored_ratios"]:
                rho = "natural" if str(unc) in ("natural", "None", "null") else float(unc)
                out.append((int(size), rho))
    return sorted(set(out), key=lambda x: (x[0], _rho_label(x[1])))


def main(args):
    cfg = _load_yaml(args.config)
    adapt_cfg = _load_yaml(args.adapt_config)
    seed = int(cfg["experiment"]["seed"])
    reps = int(adapt_cfg.get("reps", 1))
    test_ratio = float(adapt_cfg["protocol_params"]["fixed_split"]["test_ratio"])
    n_sets = int(adapt_cfg["protocol_params"]["fixed_split"]["n_episodes"])
    for g in map(_load_yaml, args.grid):                       # grids must use the same splits as the main protocol
        assert int(g["seed"]) == seed and int(g["protocol"]["reps"]) == reps, f"grid seed/reps differ from {args.config}"
        assert float(g["protocol"]["test_ratio"]) == test_ratio and int(g["protocol"]["n_episodes"]) == n_sets
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # ---- data: same reading as ExperimentRunner.load_split_data ------------------------------------------
    full_df = pd.read_csv(cfg["data"]["slid_index_path"], index_col=0)
    sources = cfg["cohorts"]["source"]
    used = full_df[full_df["project_id"].isin(sources + TARGETS)].copy()
    rna_col = next((c for c in RNA_ID_COLS if c in used.columns), None)
    agg = {"cohort": ("project_id", "first"), "n_slides": ("slide_id", "nunique"),
           "slide_ids": ("slide_id", lambda s: ";".join(sorted(map(str, s.unique()))))}
    if rna_col:
        agg["rna_sample_id"] = (rna_col, "first")
    pats = used.groupby("patient_id").agg(**agg).reset_index()
    pats.insert(2, "role", np.where(pats["cohort"].isin(TARGETS), "target", "source"))
    pats.sort_values(["role", "cohort", "patient_id"]).to_csv(out / "cohort_patients.csv", index=False)
    print(f"cohorts: {pats['cohort'].nunique()} | patients: {len(pats)} | slides: {int(pats['n_slides'].sum())}")

    # ---- source train / validation split (ExperimentRunner._source_val_split) ----------------------------
    runner = SimpleNamespace(logger=logging.getLogger("export_splits"), task="survival", cfg=cfg, base_seed=seed)
    src_df = full_df[full_df["project_id"].isin(sources)].copy()
    tr_ids, val_ids = ExperimentRunner._source_val_split(runner, src_df, val_ratio=float(cfg["train"]["source_val_ratio"]))
    src = pats[pats["role"] == "source"][["patient_id", "cohort"]].copy()
    src["set"] = np.where(src["patient_id"].isin(val_ids), "val", "train")
    assert src["patient_id"].isin(tr_ids | val_ids).all()
    src.to_csv(out / "source_split.csv", index=False)
    print(f"source split: {len(tr_ids)} train / {len(val_ids)} val patients")

    # ---- target splits and support sets (ReptileTrainer._split_target / _sample_patients_from_pool) -------
    trainer = SimpleNamespace(patient_col="patient_id", event_col="event", task="survival", _strat_col="event", rng=None)
    settings = protocols(adapt_cfg, args.grid)
    split_rows, set_rows, hash_rows, skipped = [], [], [], []
    regen = {}                                                 # (target, split) -> {"test": [...], "sets": {tuple(ids)}}
    for target in TARGETS:
        tgt_df = full_df[full_df["project_id"] == target].copy()
        tp = tgt_df.drop_duplicates("patient_id")
        natural = float(tp["event"].mean())                    # learning_curves.py: natural ratio of the whole cohort
        event = tp.set_index(tp["patient_id"].astype(str))["event"]
        splits = [ReptileTrainer._split_target(trainer, tgt_df, test_ratio, seed + r) for r in range(reps)]
        test_ids = [sorted(map(str, te["patient_id"].unique())) for _, te in splits]
        for r, (tr, _) in enumerate(splits):
            regen[(target, r)] = {"test": test_ids[r], "sets": set(),
                                  "pool": tuple(sorted(map(str, tr["patient_id"].unique())))}
            split_rows += [{"target": target, "split": r, "patient_id": p, "set": "train"}
                           for p in sorted(map(str, tr["patient_id"].unique()))]
            split_rows += [{"target": target, "split": r, "patient_id": p, "set": "test"} for p in test_ids[r]]

        for n, rho in settings:
            ratio = natural if rho == "natural" else rho
            try:                                               # same sampler and seeds as _sample_target_episodes
                sets = []
                for r, (tr, _) in enumerate(splits):
                    rng = np.random.default_rng(seed + r)
                    sets.append([list(map(str, ReptileTrainer._sample_patients_from_pool(trainer, tr, n, ratio, rng=rng)))
                                 for _ in range(n_sets)])
            except ValueError as e:                            # infeasible cell, skipped by learning_curves.py as well
                skipped.append(f"{target} n={n} rho={_rho_label(rho)}: {e}")
                continue
            for r, rep_sets in enumerate(sets):
                for i, ids in enumerate(rep_sets):
                    regen[(target, r)]["sets"].add(tuple(ids))
                    set_rows.append({"target": target, "split": r, "support_set": i, "n": n, "rho_label": _rho_label(rho),
                                     "rho": round(ratio, 4), "n_events": int(event.loc[ids].sum()),
                                     "patient_ids": ";".join(ids)})
            hash_rows.append({"target": target, "n": n, "rho_label": _rho_label(rho),
                              "split_hash": _hash(test_ids), "episodes_hash": _hash([test_ids, sets])})

    pd.DataFrame(split_rows).to_csv(out / "target_splits.csv", index=False)
    pd.DataFrame(set_rows).to_csv(out / "support_sets.csv", index=False)
    pd.DataFrame(hash_rows).to_csv(out / "hashes.csv", index=False)
    print(f"target splits: {len(TARGETS)} targets x {reps} splits | support sets: {len(set_rows)} "
          f"({len(settings)} (n, rho) settings x {reps} splits x {n_sets} per split, infeasible ones skipped)")
    for s in skipped:
        print(f"  skipped (infeasible): {s}")

    if args.results:
        verify(args.results, regen, seed, out, args.results_filter)


def verify(results_root, regen: dict, seed: int, out: Path, pattern: str):
    """Compare the regenerated lists with the patient IDs stored by the paper's test runs (paths matching `pattern`)."""
    rows = []
    for pkl in sorted(Path(results_root).rglob("test_results.pkl")):
        if pkl.parent.name != "results" or not re.search(pattern, str(pkl)):
            continue
        res = pd.read_pickle(pkl)
        if not isinstance(res, dict) or "test_patient_ids" not in res:
            continue
        found = re.findall(r"TCGA-[A-Z]+", str(pkl))
        target = found[-1] if found else None
        rep_seeds = res.get("rep_seeds") or list(range(seed, seed + len(res["test_patient_ids"])))
        n_split = n_set = n_set_ok = 0
        for r_seed, test, sets in zip(rep_seeds, res["test_patient_ids"], res.get("episode_patient_ids", [])):
            ref = regen.get((target, int(r_seed) - seed))
            if ref is None:
                continue
            n_split += sorted(map(str, test)) == ref["test"]
            n_set += len(sets)
            n_set_ok += sum(tuple(map(str, s)) in ref["sets"] or tuple(sorted(map(str, s))) == ref["pool"]
                            for s in sets)                 # n = all: the support set is the whole pool
        exp = re.search(r"Exp04b_full|Exp04b_meta|Exp04b|Exp05_LearningCurves|Exp04_LearningCurves|Exp05", str(pkl))
        rows.append({"file": str(pkl.relative_to(results_root)), "experiment": exp.group(0) if exp else "other",
                     "target": target, "splits": len(res["test_patient_ids"]),
                     "splits_matched": n_split, "support_sets": n_set, "support_sets_matched": n_set_ok})
    v = pd.DataFrame(rows)
    v.to_csv(out / "verification.csv", index=False)
    if v.empty:
        print("verification: no results files with stored patient IDs found")
        return
    v["exact"] = (v["splits_matched"] == v["splits"]) & (v["support_sets_matched"] == v["support_sets"])
    print(v.groupby("experiment").agg(files=("file", "size"), exact=("exact", "sum"),
                                      splits=("splits", "sum"), splits_matched=("splits_matched", "sum"),
                                      support_sets=("support_sets", "sum"),
                                      support_sets_matched=("support_sets_matched", "sum")).to_string())
    full = v["exact"]
    print(f"verification: {int(full.sum())}/{len(v)} results files match exactly "
          f"(splits {int(v['splits_matched'].sum())}/{int(v['splits'].sum())}, support sets "
          f"{int(v['support_sets_matched'].sum())}/{int(v['support_sets'].sum())}); details: {out / 'verification.csv'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="experiment config (data path, cohorts, seed, source_val_ratio)")
    p.add_argument("--adapt_config", required=True, help="adaptation config (reps, test_ratio, n_episodes, n, rho)")
    p.add_argument("--grid", nargs="*", default=[], help="learning-curve grid(s): extra (n, rho) settings")
    p.add_argument("--results", default=None, help="results folder to verify against (optional)")
    p.add_argument("--results_filter", default=r"Exp04b|Exp05|learning_curves",
                   help="regex on the results path: only the paper's experiments are checked")
    p.add_argument("--out", default="splits")
    main(p.parse_args())
