# learning_curves.py
"""
Learning curves on the target cohort: post-adaptation C-index (and IBS) as a function of
  - the number of labelled target patients used for adaptation (episode size n), and
  - the amount of censoring in those patients (uncensored ratio of the episode),
for every modality (RNA / WSI / WSI+RNA / WSI+RNA contrastive) x training strategy
(direct / pretrain / meta / pretrain_meta) x adaptation method.

Nothing new is implemented for training or evaluation. Per (model, strategy, target):
  1. config      : camel.utils.gen_configs.generate_config (as main_wandb.py --base_config_path)
  2. data/model  : ExperimentRunner (same loading, filtering, seed, model building, learner)
  3. checkpoint  : loaded exactly as in ReptileTrainer.run_pretrain_finetune / run_meta_learning
                   (direct: the random init built by ExperimentRunner, as in run_direct_learning)
  4. each cell   : ReptileTrainer.run_test -> _fixed_split_test, i.e. the same stratified target split
                   per repetition (seed + r), the same seeded episode sampler, the same adaptation recipes,
                   C-index, IBS and paired bootstrap. Only
                   adaptation.protocol_params.fixed_split.{episode_size, uncensored_ratio} change.
=> For a given (target, n, censoring) every model / strategy / method sees the same test patients and the
   same episodes (checked in the tables through split_hash / episodes_hash). Each cell is independent of the
   others (dedicated seeds), so results do not depend on the order, on filters or on resuming.

Usage
-----
    # all runs in the grid file (cells already done are skipped -> safe to resume)
    PYTHONPATH=src:/camel_nki_uu_mount/MIL-Lab python src/learning_curves.py run --grid src/camel/configs/Exp04_LearningCurves/learning_curves_full.yaml

    # split over SLURM jobs, e.g. one job per model / strategy
    ... run --grid ... --models WSI_only --strategies pretrain meta

    # parallel SLURM array tasks: add --no_collect, then rebuild the tables once at the end
    # rebuild the tables only (no torch needed)
    PYTHONPATH=src python src/learning_curves.py collect --grid src/camel/configs/Exp04_LearningCurves/learning_curves_full.yaml

Output
------
<output_dir>/<model>/<strategy>/<target>/                    ExperimentRunner dir (configs/, logs/, metadata.json)
        <adapt_method>/n<size>_unc<ratio>/cell.json          cell description + status
        <adapt_method>/n<size>_unc<ratio>/results/           test_results.pkl, test_predictions.pkl (from _fixed_split_test)
<output_dir>/tables/
    lc_status.csv               every cell (done / infeasible / error) with n, censoring, events per episode
    lc_episodes_long.csv        one row per (cell, rep, episode): C-index, IBS, zero-shot, deltas, vs direct
    lc_summary.csv              one row per cell: means, SD/SE, delta vs zero-shot (+ bootstrap CI), delta vs direct
    lc_summary_pooled.csv       lc_summary averaged over target cohorts
    lc_table_<metric>.csv       readable pivots: rows (target, model, strategy, method), columns (censoring, n)
    lc_table_<metric>_pooled.csv
    lc_best_strategy.csv        best training strategy per (target, model, method, n, censoring)
"""
import argparse
import gc
import hashlib
import json
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import yaml

STRATEGIES = ["direct", "pretrain", "meta", "pretrain_meta"]
MODELS = ["WSI_only", "RNA_only", "MM", "MM_Contrastive"]
RUN_MODE = {"direct": "train_test", "pretrain": "test", "meta": "test", "pretrain_meta": "test"}
NEEDS_CKPT = {"pretrain", "meta", "pretrain_meta"}
CELL_KEYS = ["model", "strategy", "adaptation", "target", "n_label", "unc_label"]


# ------------------------------------------------------------------------------------------------
# Grid helpers
# ------------------------------------------------------------------------------------------------
def load_grid(path) -> dict:
    with open(path) as f:
        grid = yaml.safe_load(f)
    grid["episode_sizes"] = [str(s) if str(s) == "all" else int(s) for s in grid["episode_sizes"]]
    grid["uncensored_ratios"] = ["natural" if str(u) in ("natural", "None", "null") else float(u)
                                 for u in grid["uncensored_ratios"]]
    return grid


def n_label(size) -> str:
    return "all" if size == "all" else f"{int(size):03d}"


def unc_label(unc) -> str:
    return "natural" if unc == "natural" else f"{float(unc):.2f}"


def grid_cells(grid):
    """(adapt_method, episode_size, uncensored) of the grid. n = all only with the natural ratio."""
    for method in grid["adapt_methods"]:
        for size in grid["episode_sizes"]:
            for unc in grid["uncensored_ratios"]:
                if size == "all" and unc != "natural":
                    continue
                yield method, size, unc


def _hash(obj) -> str:
    return hashlib.md5(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:8]


def _cell_status(cell_dir: Path):
    """status written in cell.json (done / infeasible / error / running), or None if missing/unreadable."""
    try:
        return json.loads((cell_dir / "cell.json").read_text()).get("status")
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def cell_finished(cell_dir: Path) -> bool:
    """A cell is skipped on resume only if it is complete:
      - done       : cell.json says done AND results/test_results.pkl exists
                     (a job killed while writing the pickle leaves status `running` -> re-run), or
      - infeasible : the target train split cannot provide the episode (data-determined, no need to re-check).
    error / running / missing cells are re-run."""
    status = _cell_status(cell_dir)
    if status == "infeasible":
        return True
    return status == "done" and (cell_dir / "results" / "test_results.pkl").exists()


def _write_json(path: Path, obj: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))


# ------------------------------------------------------------------------------------------------
# Run
# ------------------------------------------------------------------------------------------------
def adapt_config_for(grid: dict, model_name: str, spec: dict = None) -> str:
    """Adaptation recipes file of one (model, strategy): runs.<model>.<strategy>.adapt_config, else
    adapt_configs.<model> (one file per modality, so that `meta` adaptation reproduces each modality's
    meta-training inner loop), else the grid-wide adapt_config."""
    path = (spec or {}).get("adapt_config") or (grid.get("adapt_configs") or {}).get(model_name) \
        or grid.get("adapt_config")
    if not path:
        raise KeyError(f"no adaptation config for {model_name}: set adapt_configs.{model_name} (or adapt_config)")
    return path


def build_runner(grid: dict, model_name: str, strategy: str, target: str, spec: dict):
    """ExperimentRunner + learner + (source-trained or random) model, as main_wandb.run_single does."""
    import torch
    from camel.experiment_runner_wandb import ExperimentRunner
    from camel.utils.gen_configs import generate_config, load_base_config
    from camel.utils.checkpoint_settings import assert_matches_checkpoint

    out = Path(grid["output_dir"])
    run_dir = out / model_name / strategy / target
    run_dir.mkdir(parents=True, exist_ok=True)

    # 1. experiment config, as WandbCaller does with --base_config_path (kept next to the results)
    cfg = generate_config(base_cfg=load_base_config(spec["config"]), target=target, task=grid["task"],
                          model_name=model_name, learning_method=strategy, run_mode=RUN_MODE[strategy])
    cfg_path = run_dir / "generated_config.yaml"
    with open(cfg_path, "w") as f:
        yaml.safe_dump(cfg, f)

    proto = grid["protocol"]
    overrides = {
        "experiment.seed": int(grid["seed"]),
        "adaptation.method": grid["adapt_methods"][0],
        "adaptation.protocol": "fixed_split",
        "adaptation.reps": int(proto["reps"]),
        "adaptation.protocol_params.fixed_split.test_ratio": float(proto["test_ratio"]),
        "adaptation.protocol_params.fixed_split.n_episodes": int(proto["n_episodes"]),
        **(grid.get("config_overrides") or {}),
    }

    # 2. data, splits, model, learner (wandb is not used: a stub provides the run name)
    runner = ExperimentRunner(config_path=str(cfg_path),
                              basename=f"{model_name}/{strategy}/{target}",
                              learning_method=strategy,
                              mode=RUN_MODE[strategy],
                              checkpoint_dir=spec.get("checkpoint_dir"),
                              output_base_dir=str(out),
                              config_overrides=overrides,
                              adapt_config_path=adapt_config_for(grid, model_name, spec),
                              wandb_run=SimpleNamespace(name="learning_curves", log=lambda *a, **k: None))
    # loss (lambda_cos / margin) and, for `meta` cells, the inner loop must match the checkpoint's training run
    if strategy in NEEDS_CKPT:
        assert_matches_checkpoint(runner.cfg, spec["checkpoint_dir"], grid["adapt_methods"],
                                  where=f"{model_name} | {strategy} | {target}")
    model = runner.build_model()

    # 3. source-trained weights (as run_pretrain_finetune / run_meta_learning); direct keeps the random init
    ckpt = None
    if strategy in NEEDS_CKPT:
        ckpt = runner._get_ckpt(spec["checkpoint_dir"])
        model.load_state_dict(torch.load(ckpt, map_location=runner.device)["model_state_dict"])
    learner = runner.init_learner(model)
    return runner, learner, model, cfg_path, ckpt


def check_feasible(learner, target_df, size, ratio, test_ratio, reps, seed):
    """Use the trainer's own split + sampler to check that every repetition can provide the episode."""
    n = None
    for r in range(reps):
        train_df, _ = learner._split_target(target_df, test_ratio, seed + r)
        n_train = train_df[learner.patient_col].nunique()
        n = n_train if size == "all" else int(size)
        if n > n_train:
            return n, f"rep {r}: n={n} > {n_train} target train patients"
        try:
            learner._sample_patients_from_pool(train_df, n, ratio, rng=np.random.default_rng(0))
        except ValueError as e:
            return n, f"rep {r}: {e}"
    return n, None


def run_cell(learner, model, target_df, cell_dir: Path, method, size, unc, natural_ratio, grid, meta) -> dict:
    proto = grid["protocol"]
    seed, reps = int(grid["seed"]), int(proto["reps"])
    ratio = None if size == "all" else (natural_ratio if unc == "natural" else float(unc))
    n_episodes = 1 if size == "all" else int(proto["n_episodes"])     # n = all: every episode is the whole split

    info = {**meta, "adaptation": method, "n_label": n_label(size), "unc_label": unc_label(unc),
            "uncensored_ratio": natural_ratio if ratio is None else ratio,
            "censoring": 1 - (natural_ratio if ratio is None else ratio),
            "natural_uncensored_ratio": natural_ratio, "seed": seed, "reps": reps, "n_episodes": n_episodes,
            "test_ratio": float(proto["test_ratio"])}

    n, why = check_feasible(learner, target_df, size, ratio, info["test_ratio"], reps, seed)
    info["n_patients"] = n
    if why:
        info.update(status="infeasible", message=why)
        _write_json(cell_dir / "cell.json", info)
        learner.logger.warning(f"[learning curves] infeasible cell {cell_dir.name}: {why}")
        return info

    # the only change w.r.t. a normal test run: episode size / censoring / method of this cell
    adapt = learner.cfg["adaptation"]
    adapt["method"] = method
    adapt["protocol_params"]["fixed_split"].update(episode_size=int(n), uncensored_ratio=ratio, n_episodes=n_episodes)
    learner.output_dir = cell_dir                                 # _fixed_split_test writes <output_dir>/results

    info.update(status="running")
    _write_json(cell_dir / "cell.json", info)
    t0 = time.time()
    res = learner.run_test(target_df.copy(), model)               # = run_direct_learning / run_*_learning test phase

    # events per episode (sanity check of the requested censoring)
    ev = target_df.drop_duplicates(learner.patient_col).set_index(learner.patient_col)[learner.event_col]
    ev.index = ev.index.astype(str)
    n_ev = [int(ev.loc[list(e)].sum()) for rep in res["episode_patient_ids"] for e in rep]
    info.update(status="done", elapsed_s=round(time.time() - t0, 1),
                n_train_pool=res["n_train_patients"], n_test=res["n_test_patients"],
                events_per_episode_mean=float(np.mean(n_ev)), events_per_episode_min=int(np.min(n_ev)),
                cindex_zero_shot=res["test_metric_base"], cindex_mean=res["test_metric_mean"])
    _write_json(cell_dir / "cell.json", info)
    return info


def run(grid: dict, models=None, strategies=None, targets=None, methods=None, overwrite=False, dry_run=False,
        collect_tables=True):
    if methods:
        grid["adapt_methods"] = list(methods)
    out = Path(grid["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "grids").mkdir(exist_ok=True)
    with open(out / "grids" / f"grid_{time.strftime('%Y%m%d_%H%M%S')}.yaml", "w") as f:   # record of what was run
        yaml.safe_dump(grid, f, sort_keys=False)

    for model_name, by_strategy in grid["runs"].items():
        if models and model_name not in models:
            continue
        for strategy, spec in by_strategy.items():
            if strategies and strategy not in strategies:
                continue
            spec = spec or {}
            if not spec.get("config") or (strategy in NEEDS_CKPT and not spec.get("checkpoint_dir")):
                print(f"[skip] {model_name}/{strategy}: config/checkpoint not set in the grid file")
                continue
            for target in grid["targets"]:
                if targets and target not in targets:
                    continue
                run_dir = out / model_name / strategy / target
                todo = [(m, s, u) for m, s, u in grid_cells(grid)
                        if overwrite or not cell_finished(run_dir / m / f"n{n_label(s)}_unc{unc_label(u)}")]
                print(f"=== {model_name} | {strategy} | {target}: {len(todo)} cells to run ===")
                if dry_run or not todo:
                    continue
                try:
                    runner, learner, model, cfg_path, ckpt = build_runner(grid, model_name, strategy, target, spec)
                except Exception:
                    print(f"[error] could not build {model_name}/{strategy}/{target}:\n{traceback.format_exc()}")
                    continue

                import torch
                target_df = runner.target_df
                pats = target_df.drop_duplicates(learner.patient_col)
                natural = float(pats[learner.event_col].mean())
                meta = {"model": model_name, "strategy": strategy, "target": target,
                        "n_cohort_patients": int(len(pats)), "base_config": spec["config"],
                        "adapt_config": adapt_config_for(grid, model_name, spec),
                        "generated_config": str(cfg_path), "checkpoint": str(ckpt) if ckpt else None}

                for method, size, unc in todo:
                    cell_dir = run_dir / method / f"n{n_label(size)}_unc{unc_label(unc)}"
                    learner.logger.info(f"[learning curves] {model_name} | {strategy} | {target} | {method} | "
                                        f"n={size} | uncensored={unc}")
                    try:
                        run_cell(learner, model, target_df, cell_dir, method, size, unc, natural, grid, meta)
                    except Exception as e:
                        learner.logger.error(traceback.format_exc())
                        _write_json(cell_dir / "cell.json", {**meta, "adaptation": method, "n_label": n_label(size),
                                                             "unc_label": unc_label(unc), "status": "error",
                                                             "message": f"{type(e).__name__}: {e}"})
                    finally:                       # release adapted copies / cached blocks between cells
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                del runner, learner, model
    if collect_tables and not dry_run:      # off for parallel SLURM array tasks (one final `collect` instead)
        collect(out)


# ------------------------------------------------------------------------------------------------
# Collect -> tables
# ------------------------------------------------------------------------------------------------
BOOT_KEYS = ["test_delta", "test_delta_ci_lo", "test_delta_ci_hi", "test_delta_p",
             "test_delta_ci_pe_lo", "test_delta_ci_pe_hi",
             "test_delta_pt", "test_delta_pt_ci_lo", "test_delta_pt_ci_hi", "test_delta_pt_p"]


def _order(df: pd.DataFrame) -> pd.DataFrame:
    """Categorical ordering for readable tables (unknown values are kept, at the end)."""
    for col, order in (("model", MODELS), ("strategy", STRATEGIES)):
        if col in df:
            cats = order + sorted(set(df[col].dropna()) - set(order))
            df[col] = pd.Categorical(df[col], categories=cats, ordered=True)
    return df


def collect(out_dir) -> dict:
    out_dir = Path(out_dir)
    status, long_rows, summ_rows = [], [], []
    for cj in sorted(out_dir.rglob("cell.json")):
        info = json.loads(cj.read_text())
        info["cell_dir"] = str(cj.parent)
        status.append(info)
        pkl = cj.parent / "results" / "test_results.pkl"
        if info.get("status") != "done" or not pkl.exists():
            continue
        res = pd.read_pickle(pkl)
        key = {k: info[k] for k in CELL_KEYS}
        raw = np.asarray(res["raw_test_metrics"], dtype=float)                     # (reps, episodes)
        base = np.asarray(res["test_metric_base_per_rep"], dtype=float)             # (reps,)
        ibs = np.asarray(res.get("raw_test_ibs", np.full_like(raw, np.nan)), dtype=float)
        ibs_base = np.asarray(res.get("test_ibs_base_per_rep", np.full(len(base), np.nan)), dtype=float)
        R, E = raw.shape
        for r in range(R):
            for e in range(E):
                long_rows.append({**key, "n_patients": info["n_patients"], "censoring": info["censoring"],
                                  "rep": r, "episode": e, "cindex": raw[r, e], "cindex_zero_shot": base[r],
                                  "delta_zero_shot": raw[r, e] - base[r],
                                  "ibs": ibs[r, e], "ibs_zero_shot": ibs_base[r], "delta_ibs": ibs[r, e] - ibs_base[r]})
        rep_mean = raw.mean(1)
        delta_rep = rep_mean - base
        se = lambda x: float(np.std(x, ddof=1) / np.sqrt(len(x))) if len(x) > 1 else np.nan
        summ_rows.append({
            **key,
            "n_patients": info["n_patients"], "censoring": info["censoring"],
            "uncensored_ratio": info["uncensored_ratio"],
            "events_per_episode_mean": info.get("events_per_episode_mean"),
            "events_per_episode_min": info.get("events_per_episode_min"),
            "n_train_pool": res["n_train_patients"], "n_test": res["n_test_patients"],
            "reps": R, "n_episodes": E,
            "cindex_mean": raw.mean(), "cindex_sd_episodes": raw.std(), "cindex_se_reps": se(rep_mean),
            "cindex_zero_shot": base.mean(),
            "delta_zero_shot": delta_rep.mean(), "delta_zero_shot_se_reps": se(delta_rep),
            "frac_episodes_improved": float((raw > base[:, None]).mean()),
            "ibs_mean": np.nanmean(ibs) if np.isfinite(ibs).any() else np.nan,
            "ibs_zero_shot": np.nanmean(ibs_base) if np.isfinite(ibs_base).any() else np.nan,
            "delta_ibs": res.get("test_ibs_delta", np.nan),
            **{k: res.get(k, np.nan) for k in BOOT_KEYS},
            "split_hash": _hash(res.get("test_patient_ids")),
            "episodes_hash": _hash([res.get("test_patient_ids"), res.get("episode_patient_ids")]),
            "elapsed_s": info.get("elapsed_s"),
            "cell_dir": info["cell_dir"],
        })

    tab_dir = out_dir / "tables"
    tab_dir.mkdir(parents=True, exist_ok=True)
    status = pd.DataFrame(status)
    status.to_csv(tab_dir / "lc_status.csv", index=False)
    if not summ_rows:
        print(f"No finished cells under {out_dir}")
        return {"status": status}

    long = pd.DataFrame(long_rows)
    summ = pd.DataFrame(summ_rows)

    # --- paired comparison with direct learning (same model, method, target, n, censoring, rep, episode) ---
    dl_keys = ["model", "adaptation", "target", "n_label", "unc_label"]
    dl = long[long.strategy == "direct"][dl_keys + ["rep", "episode", "cindex"]].rename(columns={"cindex": "cindex_direct"})
    long = long.merge(dl, on=dl_keys + ["rep", "episode"], how="left")
    long["delta_direct"] = (long["cindex"] - long["cindex_direct"]).where(long.strategy != "direct")
    vs = (long.groupby(CELL_KEYS, observed=True)
              .agg(delta_direct=("delta_direct", "mean"),
                   frac_episodes_beat_direct=("delta_direct", lambda d: float((d.dropna() > 0).mean()) if d.notna().any() else np.nan))
              .reset_index())
    summ = summ.merge(vs, on=CELL_KEYS, how="left")
    dl_hash = summ[summ.strategy == "direct"][dl_keys + ["episodes_hash"]].rename(columns={"episodes_hash": "_h_dl"})
    summ = summ.merge(dl_hash, on=dl_keys, how="left")
    summ["paired_with_direct"] = summ["episodes_hash"] == summ["_h_dl"]
    summ = summ.drop(columns="_h_dl")

    # --- pairing check: one split/episode set per (target, n, censoring) across models and strategies ---
    n_hash = summ.groupby(["target", "n_label", "unc_label"])["episodes_hash"].nunique()
    if (n_hash > 1).any():
        print("WARNING: different test splits/episodes for the same (target, n, censoring) — not paired:\n"
              f"{n_hash[n_hash > 1]}")

    sort_cols = ["target", "model", "strategy", "adaptation", "unc_label", "n_label"]
    long, summ = _order(long).sort_values(sort_cols + ["rep", "episode"]), _order(summ).sort_values(sort_cols)
    long.to_csv(tab_dir / "lc_episodes_long.csv", index=False)
    summ.to_csv(tab_dir / "lc_summary.csv", index=False)

    # --- pooled over target cohorts (each target weighted equally) ---
    pool_keys = ["model", "strategy", "adaptation", "n_label", "unc_label"]
    metrics = ["cindex_mean", "cindex_zero_shot", "delta_zero_shot", "delta_direct", "ibs_mean", "delta_ibs",
               "frac_episodes_improved", "censoring", "n_patients"]
    pooled = summ.groupby(pool_keys, observed=True)[metrics].mean()
    pooled["cindex_se_targets"] = summ.groupby(pool_keys, observed=True)["cindex_mean"].sem()
    pooled["delta_zero_shot_se_targets"] = summ.groupby(pool_keys, observed=True)["delta_zero_shot"].sem()
    pooled["n_targets"] = summ.groupby(pool_keys, observed=True)["target"].nunique()
    pooled = pooled.reset_index()
    pooled.to_csv(tab_dir / "lc_summary_pooled.csv", index=False)

    # --- readable pivots: rows (target, model, strategy, method), columns (censoring, n) ---
    def pivot(df, value, err, rows, name):
        cell = df[value].map("{:.3f}".format) + (" ± " + df[err].map("{:.3f}".format) if err else "")
        cell = cell.where(df[value].notna(), "")
        t = (df.assign(_cell=cell).pivot_table(index=rows, columns=["unc_label", "n_label"], values="_cell",
                                               aggfunc="first", observed=True))
        t.to_csv(tab_dir / f"lc_table_{name}.csv")
        return t

    rows = ["target", "model", "strategy", "adaptation"]
    pivot(summ, "cindex_mean", "cindex_se_reps", rows, "cindex")
    pivot(summ, "delta_zero_shot", "delta_zero_shot_se_reps", rows, "delta_zero_shot")
    pivot(summ, "delta_direct", None, rows, "delta_direct")
    pivot(summ, "ibs_mean", None, rows, "ibs")
    pivot(pooled, "cindex_mean", "cindex_se_targets", rows[1:], "cindex_pooled")
    pivot(pooled, "delta_zero_shot", "delta_zero_shot_se_targets", rows[1:], "delta_zero_shot_pooled")

    # --- best strategy per (target, model, method, n, censoring) ---
    best = (summ.dropna(subset=["cindex_mean"])
                .sort_values("cindex_mean", ascending=False)
                .groupby(["target", "model", "adaptation", "unc_label", "n_label"], observed=True)
                .head(1)[["target", "model", "adaptation", "unc_label", "n_label", "n_patients", "strategy", "cindex_mean"]]
                .sort_values(["target", "model", "adaptation", "unc_label", "n_label"]))
    best.to_csv(tab_dir / "lc_best_strategy.csv", index=False)

    n_done = int((status.status == "done").sum())
    print(f"Tables written to {tab_dir} | cells: {n_done} done, "
          f"{int((status.status == 'infeasible').sum())} infeasible, {int((status.status == 'error').sum())} errors")
    return {"status": status, "long": long, "summary": summ, "pooled": pooled, "best": best}


# ------------------------------------------------------------------------------------------------
def _parse_args():
    p = argparse.ArgumentParser(description="Few-shot learning curves on the target cohort")
    p.add_argument("command", choices=["run", "collect"])
    p.add_argument("--grid", required=True, help="learning_curves.yaml")
    p.add_argument("--models", nargs="+", default=None, help="subset of grid runs (e.g. MM WSI_only)")
    p.add_argument("--strategies", nargs="+", default=None, choices=STRATEGIES)
    p.add_argument("--targets", nargs="+", default=None)
    p.add_argument("--adapt_methods", nargs="+", default=None, help="override adapt_methods of the grid file")
    p.add_argument("--overwrite", action="store_true", help="re-run cells that already have results")
    p.add_argument("--dry_run", action="store_true", help="only print how many cells would run")
    p.add_argument("--no_collect", action="store_true",
                   help="do not rebuild the tables at the end (parallel jobs: run `collect` once when all are done)")
    return p.parse_args()


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore", category=UserWarning)
    args = _parse_args()
    grid = load_grid(args.grid)
    if args.command == "run":
        run(grid, models=args.models, strategies=args.strategies, targets=args.targets,
            methods=args.adapt_methods, overwrite=args.overwrite, dry_run=args.dry_run,
            collect_tables=not args.no_collect)
    else:
        collect(grid["output_dir"])
