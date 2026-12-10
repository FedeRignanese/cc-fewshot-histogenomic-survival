"""
loco_selection.py — Post-adaptation model selection for CAMEL.

Selects architecture / hyperparameters by LEAVE-ONE-COHORT-OUT (LOCO) validation on the
SOURCE cohorts, scoring each configuration by its *post-adaptation* target C-index on
held-out pseudo-target cohorts. This makes the selection objective match the deployment
objective (adapt to an unseen cohort), instead of using source-validation C-index — which
the audit showed anti-correlates with post-adaptation target performance.

It is a DRIVER on top of the existing pipeline. It does not modify metatrainer.py or
experiment_runner_wandb.py. For each fold it rewrites cfg['cohorts'] via the existing
dot-notation config_overrides mechanism and calls the normal
ExperimentRunner.build_model / init_learner / run path, then reads results['test_metric_mean']
(post-adaptation mean C-index on the held-out pseudo-target's fixed test split).

Two ways to choose the pseudo-target set (see choose_validation_cohorts):
  (a) mode="random"   — LOCO over n randomly chosen source cohorts (a subset, to cap cost).
  (b) mode="explicit" — LOCO over an explicitly named list of source cohorts.

INVARIANTS enforced (these are what make the protocol valid — do not remove):
  * The real held-out target is SEALED: it is never a source and never a pseudo-target.
  * The pseudo-target set is chosen ONCE and reused for every hyperparameter config, so all
    configs are scored on the same validation problem.
  * Each fold trains on ALL remaining sources (real target excluded) and adapts+tests on the
    single held-out pseudo-target, using the SAME adaptation recipe that will be applied to
    the real target (so folds are comparable to each other and to final deployment).
  * hyperparameter grids should vary only TRAINING / ARCHITECTURE keys, never the
    test-time adaptation recipe (guarded by FROZEN_ADAPTATION_PREFIXES below).

Drop this file at:  src/camel/selection/loco_selection.py
"""

from __future__ import annotations

import copy
import itertools
import warnings
from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence

import numpy as np

# The project entry point. Import path assumes this file lives under src/camel/selection/.
# Adjust if you place it elsewhere.
from camel.experiment_runner_wandb import ExperimentRunner


# ----------------------------------------------------------------------------------------
# Configuration-key prefixes that control the TEST-TIME ADAPTATION RECIPE.
# A hyperparameter grid must NOT vary these: the adaptation recipe must be identical across
# folds and identical to what you will apply on the real target, otherwise the folds are not
# comparable. Adjust this list to match your config schema (verify against base.yaml before
# running — these are the paths the adaptation phase reads; if your schema differs, fix here
# rather than letting an adaptation key leak into the search).
FROZEN_ADAPTATION_PREFIXES: tuple[str, ...] = (
    "adaptation.",          # e.g. adaptation.finetune_lr, adaptation.n_episodes, adaptation.episode_size
    "train.adaptation.",
)


# ========================================================================================
# 1. Choose the pseudo-target set (called ONCE, before the hyperparameter loop)
# ========================================================================================
def choose_validation_cohorts(
    all_source_cohorts: Sequence[str],
    real_target: str | None,
    mode: str,
    n: int | None = None,
    names: Sequence[str] | None = None,
    seed: int = 333,
) -> list[str]:
    """
    Decide which source cohorts act as pseudo-targets (one held out per LOCO fold).

    Args:
      all_source_cohorts : the full source pool (e.g. cfg['cohorts']['source']).
      real_target        : the sealed real target cohort (excluded from validation), or None.
      mode               : "random"  -> behaviour (a): pick n cohorts at random.
                           "explicit"-> behaviour (b): use the given `names`.
      n                  : (mode="random") how many pseudo-targets to rotate through
                           (= number of folds you average over). None or >= len(pool) -> all.
      names              : (mode="explicit") the cohort name(s) to use as pseudo-targets.
      seed               : RNG seed for the random draw. The draw is frozen so every
                           hyperparameter config is scored on the same folds.

    Returns:
      A deterministic, de-duplicated list of pseudo-target cohorts, real_target excluded.
    """
    pool = [c for c in dict.fromkeys(all_source_cohorts) if c != real_target]
    if not pool:
        raise ValueError("No source cohorts available to use as pseudo-targets.")

    if mode == "random":
        rng = np.random.default_rng(seed)
        k = len(pool) if (n is None or n >= len(pool)) else int(n)
        if k < 1:
            raise ValueError("n must be >= 1.")
        idx = rng.permutation(len(pool))[:k]
        chosen = [pool[i] for i in sorted(idx.tolist())]

    elif mode == "explicit":
        if not names:
            raise ValueError('mode="explicit" requires `names` (a cohort name or list).')
        if isinstance(names, str):
            names = [names]
        chosen = list(dict.fromkeys(names))
        bad = [c for c in chosen if c not in pool]
        if bad:
            raise ValueError(
                f"Named validation cohort(s) {bad} are not in the source pool "
                f"(or equal the sealed real target {real_target!r}). Pool = {pool}."
            )
    else:
        raise ValueError(f'mode must be "random" or "explicit", got {mode!r}.')

    if real_target is not None and real_target in chosen:
        raise ValueError(
            f"Real target {real_target!r} must never be a pseudo-target — this would leak the test set."
        )
    if len(chosen) == 1:
        warnings.warn(
            f"Only ONE pseudo-target ({chosen[0]}). This selects hyperparameters tuned to that "
            f"single cohort's biology and gives a high-variance estimate of transfer to an unseen "
            f"cohort. Prefer >= 3 folds unless you have a specific reason to fix one.",
            stacklevel=2,
        )
    return chosen


# ========================================================================================
# 2. Evaluate ONE hyperparameter configuration by LOCO (leave-one-cohort-out)
# ========================================================================================
@dataclass
class FoldResult:
    pseudo_target: str
    train_sources: list[str]
    post_adapt_mean: float          # results['test_metric_mean']  (the selection signal)
    post_adapt_std: float           # results['test_metric_std']
    base_cindex: float              # results['test_metric_base']  (zero-shot, for context)
    delta: float                    # post_adapt_mean - base_cindex


@dataclass
class ConfigResult:
    hp_overrides: dict
    folds: list[FoldResult] = field(default_factory=list)
    score_mean: float = float("nan")   # mean over folds of post-adaptation C-index
    score_std: float = float("nan")    # std over folds (dispersion across cohorts)
    penalized_score: float = float("nan")  # mean - lambda_std * std  (the ranking key)


def _check_no_adaptation_keys(hp_overrides: dict) -> None:
    leaked = [k for k in hp_overrides
              if any(k == p.rstrip(".") or k.startswith(p) for p in FROZEN_ADAPTATION_PREFIXES)]
    if leaked:
        raise ValueError(
            f"Hyperparameter overrides contain test-time adaptation keys {leaked}. "
            f"The adaptation recipe must be FIXED across folds and equal to what you apply on the "
            f"real target. Remove these from the search (or, deliberately, move them out of "
            f"FROZEN_ADAPTATION_PREFIXES if you truly intend to select the adaptation recipe too "
            f"— then you must apply the selected recipe unchanged to the real target)."
        )


def evaluate_config_loco(
    base_config_path: str,
    learning_method: str,
    hp_overrides: dict,
    pseudo_targets: Sequence[str],
    all_source_cohorts: Sequence[str],
    real_target: str | None,
    output_base_dir: str = "./loco_selection",
    lambda_std: float = 0.0,
    extra_overrides: dict | None = None,
    runner_kwargs: dict | None = None,
) -> ConfigResult:
    """
    Score one hyperparameter configuration by leave-one-cohort-out over `pseudo_targets`.

    For each pseudo-target c:
        sources_fold = all_source_cohorts - {c, real_target}
        cfg['cohorts'] := source=sources_fold, target=c, validation=[]  (val carved from sources)
        run the normal train+adapt+test pipeline, read results['test_metric_mean'].
    Aggregate across folds:  score = mean(post-adaptation C-index),  penalized = mean - lambda_std*std.

    `hp_overrides` are the TRAINING/ARCH hyperparameters under test (dot-notation, e.g.
    {'model.rna_encoder.layer_sizes': [5000, 768], 'train.pretrain.optimizer.lr': 5e-5}).
    They must not touch the adaptation recipe (enforced).

    `extra_overrides` are constant dot-notation overrides applied to every fold (e.g. task,
    modalities, data paths) that are not part of the search.
    """
    _check_no_adaptation_keys(hp_overrides)
    runner_kwargs = dict(runner_kwargs or {})
    extra_overrides = dict(extra_overrides or {})

    result = ConfigResult(hp_overrides=dict(hp_overrides))

    for c in pseudo_targets:
        if c == real_target:
            raise ValueError(f"Pseudo-target {c!r} equals the sealed real target — refusing (leak).")

        sources_fold = [s for s in dict.fromkeys(all_source_cohorts) if s not in (c, real_target)]
        if not sources_fold:
            raise ValueError(f"Fold '{c}': no remaining source cohorts to train on.")

        overrides: dict = {}
        overrides.update(extra_overrides)
        overrides.update(hp_overrides)                       # search params last-but-one
        overrides["cohorts.source"] = sources_fold           # cohort assignment is authoritative
        overrides["cohorts.target"] = c
        overrides["cohorts.validation"] = []                 # carve val from remaining sources (val_ratio)

        # Fresh runner per fold: reloads config, re-splits data, rebuilds model.
        runner = ExperimentRunner(
            config_path=base_config_path,
            basename=f"loco_{learning_method}_val-{c}",
            learning_method=learning_method,
            mode="train_test",
            config_overrides=overrides,
            output_base_dir=output_base_dir,
            **runner_kwargs,
        )
        model = runner.build_model()
        learner = runner.init_learner(model)
        _model, results, _val = runner.run(model, learner, learning_method, mode="train_test")

        post_mean = float(results["test_metric_mean"])
        base_c = float(results.get("test_metric_base", float("nan")))
        result.folds.append(FoldResult(
            pseudo_target=c,
            train_sources=sources_fold,
            post_adapt_mean=post_mean,
            post_adapt_std=float(results.get("test_metric_std", float("nan"))),
            base_cindex=base_c,
            delta=post_mean - base_c,
        ))

    means = np.array([f.post_adapt_mean for f in result.folds], dtype=float)
    result.score_mean = float(np.mean(means))
    result.score_std = float(np.std(means))
    result.penalized_score = result.score_mean - lambda_std * result.score_std
    return result


# ========================================================================================
# 3. Select the best configuration over a grid / list of configurations
# ========================================================================================
def expand_grid(grid: dict[str, Sequence]) -> list[dict]:
    """Cartesian product of a dot-notation hyperparameter grid -> list of override dicts."""
    keys = list(grid.keys())
    return [dict(zip(keys, combo)) for combo in itertools.product(*(grid[k] for k in keys))]


def select_hyperparameters(
    base_config_path: str,
    learning_method: str,
    configs: Iterable[dict],
    *,
    # --- pseudo-target selection (choose ONE behaviour) ---
    all_source_cohorts: Sequence[str],
    real_target: str | None,
    val_mode: str = "random",              # "random" (a) or "explicit" (b)
    n_val_cohorts: int | None = None,      # (a) number of folds to average over; None -> all
    val_cohort_names: Sequence[str] | None = None,  # (b) explicit pseudo-target list/name
    val_seed: int = 333,
    # --- scoring / bookkeeping ---
    lambda_std: float = 0.0,               # penalize dispersion across cohorts: score = mean - lambda*std
    output_base_dir: str = "./loco_selection",
    extra_overrides: dict | None = None,
    runner_kwargs: dict | None = None,
    progress: Callable[[str], None] = print,
) -> tuple[dict, list[ConfigResult]]:
    """
    Run LOCO post-adaptation selection over `configs` (dicts of dot-notation overrides).

    Returns (best_hp_overrides, all_results_sorted_desc_by_penalized_score).
    The pseudo-target set is chosen ONCE here and reused for every config (comparability).
    The winner is *not* the reported number — feed best_hp_overrides to
    final_evaluate_on_target() to get the deployment estimate on the sealed real target.
    """
    pseudo_targets = choose_validation_cohorts(
        all_source_cohorts=all_source_cohorts,
        real_target=real_target,
        mode=val_mode,
        n=n_val_cohorts,
        names=val_cohort_names,
        seed=val_seed,
    )
    progress(f"[LOCO] pseudo-targets (frozen, reused for all configs): {pseudo_targets}")
    progress(f"[LOCO] sealed real target (never validated): {real_target}")

    configs = list(configs)
    results: list[ConfigResult] = []
    for i, hp in enumerate(configs, 1):
        progress(f"[LOCO] config {i}/{len(configs)}: {hp}")
        res = evaluate_config_loco(
            base_config_path=base_config_path,
            learning_method=learning_method,
            hp_overrides=hp,
            pseudo_targets=pseudo_targets,
            all_source_cohorts=all_source_cohorts,
            real_target=real_target,
            output_base_dir=output_base_dir,
            lambda_std=lambda_std,
            extra_overrides=extra_overrides,
            runner_kwargs=runner_kwargs,
        )
        progress(f"        mean post-adapt C={res.score_mean:.4f} ± {res.score_std:.4f} "
                 f"(penalized {res.penalized_score:.4f})")
        results.append(res)

    results.sort(key=lambda r: r.penalized_score, reverse=True)
    if not results:
        raise ValueError("No configurations were evaluated.")
    best = results[0].hp_overrides
    progress(f"[LOCO] WINNER (penalized {results[0].penalized_score:.4f}): {best}")
    return best, results


# ========================================================================================
# 4. Final, one-shot evaluation on the SEALED real target (the reported number)
# ========================================================================================
def final_evaluate_on_target(
    base_config_path: str,
    learning_method: str,
    best_hp_overrides: dict,
    all_source_cohorts: Sequence[str],
    real_target: str,
    output_base_dir: str = "./loco_final",
    extra_overrides: dict | None = None,
    runner_kwargs: dict | None = None,
) -> dict:
    """
    Retrain under the LOCO-selected hyperparameters on ALL source cohorts, then adapt + test
    ONCE on the real target. This is the only time the real target is touched, and this is the
    number you report. The adaptation recipe is whatever the config specifies (must match the
    recipe used during LOCO selection).
    """
    _check_no_adaptation_keys(best_hp_overrides)
    overrides: dict = {}
    overrides.update(dict(extra_overrides or {}))
    overrides.update(best_hp_overrides)
    overrides["cohorts.source"] = [s for s in dict.fromkeys(all_source_cohorts) if s != real_target]
    overrides["cohorts.target"] = real_target
    overrides["cohorts.validation"] = []

    runner = ExperimentRunner(
        config_path=base_config_path,
        basename=f"final_{learning_method}_target-{real_target}",
        learning_method=learning_method,
        mode="train_test",
        config_overrides=overrides,
        output_base_dir=output_base_dir,
        **dict(runner_kwargs or {}),
    )
    model = runner.build_model()
    learner = runner.init_learner(model)
    _model, results, _val = runner.run(model, learner, learning_method, mode="train_test")
    return results


# ========================================================================================
# Example usage (commented; does not run on import)
# ========================================================================================
if __name__ == "__main__":
    BASE_CFG = "src/camel/configs/base.yaml"
    SOURCES = ["LIHC", "OV", "LUSC", "CESC", "KIRP", "STAD", "SARC", "SKCM", "COAD"]
    REAL_TARGET = "BRCA"   # sealed; never validated

    # A small TRAINING/ARCH grid (RNA meta example). Vary only training/arch keys.
    grid = {
        "model.rna_encoder.layer_sizes": [[5000, 768], [1024, 768]],
        "train.meta.optimizer.inner.lr": [5e-3, 1e-3],
        "train.meta.k_steps_inn": [3, 5],
    }
    configs = expand_grid(grid)

    # Behaviour (a): LOCO over 4 random source cohorts (cost cap), average over them.
    best_a, table_a = select_hyperparameters(
        base_config_path=BASE_CFG,
        learning_method="meta",
        configs=configs,
        all_source_cohorts=SOURCES,
        real_target=REAL_TARGET,
        val_mode="random",
        n_val_cohorts=4,
        lambda_std=0.5,          # prefer configs that adapt well *and* consistently
    )

    # Behaviour (b): LOCO over an explicitly named pseudo-target set.
    best_b, table_b = select_hyperparameters(
        base_config_path=BASE_CFG,
        learning_method="meta",
        configs=configs,
        all_source_cohorts=SOURCES,
        real_target=REAL_TARGET,
        val_mode="explicit",
        val_cohort_names=["LIHC", "STAD", "SKCM"],
    )

    # Report: retrain under the winner on all sources, adapt+test once on the sealed target.
    final = final_evaluate_on_target(
        base_config_path=BASE_CFG,
        learning_method="meta",
        best_hp_overrides=best_a,
        all_source_cohorts=SOURCES,
        real_target=REAL_TARGET,
    )
    print("Final target result:", final["test_metric_mean"], "±", final["test_metric_std"])
