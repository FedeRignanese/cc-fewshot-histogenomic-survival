# adaptation.py
"""
Few-shot adaptation recipes for target-cohort evaluation.

An adaptation METHOD is a short list of STAGES. Each stage says
  - which parameters are trainable  (scope: "all" | "head" | "lora"),
  - where its hyper-parameters live (a block under adaptation.adapt_method_params),
  - how long it runs                (either `epochs` -> supervised loop with early stopping,
                                     or `steps`  -> K full-batch steps, Reptile-style).

The same recipe is applied unchanged to every training strategy (DL / PFL / MeL),
so differences in post-adaptation C-index can be attributed to the initialisation.

    method      stages                                   reference
    ---------   --------------------------------------   ---------------------------
    full        [ft: all]                                 standard fine-tuning
    head        [lp: head]                                linear/head probing
    lp_ft       [lp: head] -> [ft: all]                   Kumar et al., ICLR 2022
    llrd        [ft: all, optimizer.lr_decay < 1]         Howard & Ruder, ACL 2018
    lora        [lora: LoRA adapters on encoders + head]  Hu et al., ICLR 2022
    finetune    [ft: all]   (legacy PFL default)          previous CAMEL behaviour
    meta        [ft: all]   (legacy MeL default, `steps`) previous CAMEL behaviour
"""
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Set

import torch.nn as nn

from camel.mymodels.lora import LORA_TAG

HEAD_PREFIX = "surv_head."

# method -> list of (stage_name, scope, sub-block key inside the method block; "" = the block itself)
RECIPES: Dict[str, List[tuple]] = {
    "full":     [("ft", "all", "")],
    "head":     [("lp", "head", "")],
    "lp_ft":    [("lp", "head", "lp"), ("ft", "all", "ft")],
    "llrd":     [("ft", "all", "")],
    "lora":     [("lora", "lora", "")],
    "finetune": [("ft", "all", "")],
    "meta":     [("ft", "all", "")],
}
ADAPT_METHODS = tuple(RECIPES)
EARLY_STOPPING_MODES = ("train_loss", "source_val", "none")

# Adaptation used when `adaptation.method` is NOT set (legacy behaviour, per training strategy).
# "direct_legacy" is not a recipe: it is the train.direct.* loop in ReptileTrainer.run_direct_learning.
LEGACY_ADAPT_DEFAULTS: Dict[str, str] = {
    "pretrain":      "finetune",
    "meta":          "meta",
    "pretrain_meta": "meta",
    "direct":        "direct_legacy",
}


def resolve_adapt_method(adapt_cfg: Optional[dict], learning_method: Optional[str] = None,
                         fallback: Optional[str] = None, source: Optional[str] = None) -> tuple:
    """
    Single place that decides which adaptation method is used on the target cohort.
    Returns (method, source):
      - adaptation.method set (config file, --adapt_config or --adapt_method) -> that method;
        `source` describes where it came from (default: "adaptation.method").
      - otherwise -> legacy default (`fallback` if given, else LEGACY_ADAPT_DEFAULTS[learning_method]).
    """
    method = (adapt_cfg or {}).get("method")
    if method:
        return method, (source or "adaptation.method")
    legacy = fallback or LEGACY_ADAPT_DEFAULTS.get(learning_method)
    return legacy, f"legacy default for learning_method='{learning_method}' (adaptation.method not set)"

_SCOPES: Dict[str, Callable[[str], bool]] = {
    "all":  lambda name: True,
    "head": lambda name: name.startswith(HEAD_PREFIX),
    "lora": lambda name: name.startswith(HEAD_PREFIX) or LORA_TAG in name,   # encoder base weights frozen
}


@dataclass(frozen=True)
class AdaptStage:
    name: str        # "lp" | "ft"  (logging only)
    scope: str       # key of _SCOPES
    cfg_path: str    # dotted cfg path of this stage's block; its optimizer is at f"{cfg_path}.optimizer"
    params: dict     # the block itself: epochs|steps, optimizer, batch_accum, early_stop_patience, min_delta

    @property
    def uses_steps(self) -> bool:
        return "steps" in self.params


def build_stages(method: str, adapt_cfg: dict) -> List[AdaptStage]:
    """Translate `adaptation.adapt_method_params.<method>` into an ordered list of validated stages."""
    if method not in RECIPES:
        raise ValueError(f"Unknown adaptation method '{method}'. Valid: {ADAPT_METHODS}")
    block = (adapt_cfg.get("adapt_method_params") or {}).get(method)
    if block is None:
        raise KeyError(f"Missing config block adaptation.adapt_method_params.{method}")

    root = f"adaptation.adapt_method_params.{method}"
    stages = []
    for name, scope, sub in RECIPES[method]:
        params = block[sub] if sub else block
        stage = AdaptStage(name, scope, f"{root}.{sub}" if sub else root, params)
        _validate_stage(method, stage)
        stages.append(stage)
    return stages


def _validate_stage(method: str, stage: AdaptStage) -> None:
    p, where = stage.params, stage.cfg_path
    if ("epochs" in p) == ("steps" in p):
        raise ValueError(f"{where}: define exactly one of 'epochs' (supervised loop) or 'steps' (K full-batch steps).")
    if "optimizer" not in p:
        raise KeyError(f"{where}: missing 'optimizer' block.")
    lr_decay = float(p["optimizer"].get("lr_decay", 1.0))
    if method == "llrd" and not lr_decay < 1.0:
        raise ValueError(f"{where}: method 'llrd' requires optimizer.lr_decay < 1 (got {lr_decay}).")
    if method == "full" and lr_decay != 1.0:
        raise ValueError(f"{where}: method 'full' requires optimizer.lr_decay == 1 (got {lr_decay}); use 'llrd' instead.")
    if stage.scope == "lora" and int((p.get("lora") or {}).get("rank", 0)) <= 0:
        raise ValueError(f"{where}: scope 'lora' requires a 'lora' block with rank > 0.")


# ---------------------------------------------------------------------------------------------
# Parameter scopes
# ---------------------------------------------------------------------------------------------
def trainable_names(model: nn.Module) -> Set[str]:
    return {n for n, p in model.named_parameters() if p.requires_grad}


def set_trainable(model: nn.Module, scope: str, allowed: Optional[Set[str]] = None) -> int:
    """
    Set requires_grad according to `scope`. Parameters outside `allowed` (e.g. a backbone that was
    frozen at build time via freeze_backbone) are never unfrozen; LoRA parameters, created after
    `allowed` was recorded, are always allowed. Returns the number of trainable params.
    """
    in_scope = _SCOPES[scope]
    for name, p in model.named_parameters():
        p.requires_grad_(in_scope(name) and (allowed is None or name in allowed or LORA_TAG in name))
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if n_trainable == 0:
        raise ValueError(f"Scope '{scope}' leaves no trainable parameters.")
    return n_trainable


def train_mode(model: nn.Module) -> nn.Module:
    """
    model.train(), but top-level branches whose parameters are all frozen are kept in eval mode,
    so a frozen encoder behaves as a fixed feature extractor (no dropout noise on its features).
    When everything is trainable this is identical to model.train().
    """
    model.train()
    for branch in model.children():
        params = list(branch.parameters())
        if params and not any(p.requires_grad for p in params):
            branch.eval()
    return model
