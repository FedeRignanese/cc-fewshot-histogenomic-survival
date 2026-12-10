# checkpoint_settings.py
"""
Consistency checks between a test/adaptation config and the source-trained checkpoint it adapts.

Two settings must match the checkpoint's own training run (its config saved in <run_dir>/configs/):

  1. Contrastive loss (multimodal models). With `full` / `meta` / `lp_ft` / `llrd` / `lora` adaptation the
     encoders are trained on the target episodes, so train.loss.{lambda_cos, margin} shapes the adaptation
     gradients. They must be the values the checkpoint was trained with (e.g. glad-sweep-2: 0.1 / 0.0,
     good-sweep-4: 0.1 / 0.3), not the generic MM_Contrastive defaults (1.0 / 0.3).
  2. Meta-adaptation inner loop. `meta` adaptation of a meta-trained checkpoint (learning method meta /
     pretrain_meta) must reproduce the inner loop it was meta-trained with:
     adaptation.adapt_method_params.meta.{steps, optimizer.name/lr/weight_decay}
        == train.meta.{k_steps_inn, optimizer.inner.name/lr/weight_decay}.

Used by main_wandb.py (run_single) and learning_curves.py (build_runner); both stop on a mismatch.
"""
import math
from pathlib import Path
from typing import List, Optional

import yaml


def checkpoint_run_config(ckpt_dir) -> Optional[dict]:
    """Config saved by the run that produced the checkpoint (<run_dir>/configs/*_config.yaml, latest), or None.
    ckpt_dir: .../sweep/<run>/checkpoints (the run folder is its parent)."""
    if not ckpt_dir:
        return None
    cfgs = sorted((Path(ckpt_dir).parent / "configs").glob("*_config.yaml"))
    return yaml.safe_load(cfgs[-1].read_text()) if cfgs else None


def _same(a, b) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-12)
    return a == b


def checkpoint_mismatches(cfg: dict, ckpt_dir, adapt_methods) -> List[str]:
    """
    Settings of `cfg` (the final run config: after generate_config, --adapt_config and overrides) that differ
    from the checkpoint's training config.

    Args:
        cfg           : run config (dict).
        ckpt_dir      : checkpoint folder (.../sweep/<run>/checkpoints); None (direct learning) -> no check.
        adapt_methods : adaptation method(s) the run will use, e.g. 'meta' or ['head', 'meta'].
    Returns:
        list of human-readable mismatches ([] = consistent, or nothing to compare).
    """
    ck = checkpoint_run_config(ckpt_dir)
    if ck is None:
        return []
    methods = {adapt_methods} if isinstance(adapt_methods, str) else set(adapt_methods or [])
    out = []

    # 1. contrastive loss (only multimodal models have a contrastive term)
    if set(cfg.get("modalities") or []) >= {"rna", "wsi"}:
        run_loss = (cfg.get("train") or {}).get("loss") or {}
        ck_loss = (ck.get("train") or {}).get("loss") or {}
        ck_lam = float(ck_loss.get("lambda_cos") or 0.0)
        run_lam = float(run_loss.get("lambda_cos") or 0.0)
        if not _same(run_lam, ck_lam):
            out.append(f"train.loss.lambda_cos = {run_lam} but the checkpoint was trained with {ck_lam}")
        if ck_lam > 0 and not _same(float(run_loss.get("margin") or 0.0), float(ck_loss.get("margin") or 0.0)):
            out.append(f"train.loss.margin = {run_loss.get('margin')} but the checkpoint was trained with "
                       f"{ck_loss.get('margin')}")

    # 2. meta-adaptation inner loop (only for a meta-trained checkpoint)
    ck_meta = (ck.get("train") or {}).get("meta") or {}
    ck_lm = ck.get("learning_method")
    meta_trained = ck_lm in ("meta", "pretrain_meta") or (ck_lm is None and "k_steps_inn" in ck_meta)
    if "meta" in methods and meta_trained and ck_meta:
        block = ((cfg.get("adaptation") or {}).get("adapt_method_params") or {}).get("meta") or {}
        opt = block.get("optimizer") or {}
        inner = (ck_meta.get("optimizer") or {}).get("inner") or {}
        pairs = [("steps", block.get("steps"), "train.meta.k_steps_inn", ck_meta.get("k_steps_inn")),
                 ("optimizer.name", opt.get("name"), "train.meta.optimizer.inner.name", inner.get("name")),
                 ("optimizer.lr", opt.get("lr"), "train.meta.optimizer.inner.lr", inner.get("lr")),
                 ("optimizer.weight_decay", opt.get("weight_decay"),
                  "train.meta.optimizer.inner.weight_decay", inner.get("weight_decay"))]
        for k, v, ck_k, ck_v in pairs:
            if ck_v is not None and not _same(v, ck_v):
                out.append(f"adaptation.adapt_method_params.meta.{k} = {v} but the checkpoint's {ck_k} = {ck_v}")
    return out


def assert_matches_checkpoint(cfg: dict, ckpt_dir, adapt_methods, where: str = "") -> None:
    """Raise ValueError listing every mismatch from checkpoint_mismatches (no-op without a checkpoint)."""
    bad = checkpoint_mismatches(cfg, ckpt_dir, adapt_methods)
    if bad:
        raise ValueError(f"{where + ': ' if where else ''}config does not match the checkpoint "
                         f"{Path(ckpt_dir).parent.name}:\n  - " + "\n  - ".join(bad) +
                         "\nFix the base config (train.loss) or use the modality's adaptation file "
                         "(Exp04_adapt_methods_<RNA|WSI>.yaml).")
