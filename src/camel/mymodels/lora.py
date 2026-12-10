# lora.py
"""
Low-Rank Adaptation (LoRA; Hu et al., ICLR 2022) for the encoder nn.Linear layers.

    y = W x + b + (alpha / r) * B A dropout(x),    W, b frozen;  A ∈ R^{r×in}, B ∈ R^{out×r} trainable

B is zero-initialised, so a freshly injected model computes exactly the same function as before.
After adaptation, `merge_lora` folds ΔW = (alpha/r)·B·A into W and restores plain nn.Linear modules,
so the adapted model has the original architecture / state_dict keys.
"""
import math
from typing import Iterable, List

import torch
import torch.nn as nn

LORA_TAG = "lora_"          # substring identifying LoRA parameters (lora_A, lora_B)


class LoRALinear(nn.Module):
    """Wraps a frozen nn.Linear with a trainable low-rank update."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        if rank <= 0:
            raise ValueError(f"LoRA rank must be > 0 (got {rank}).")
        self.base = base
        self.base.requires_grad_(False)
        self.scaling = float(alpha) / rank
        kw = dict(device=base.weight.device, dtype=base.weight.dtype)
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, **kw))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, **kw))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))          # as nn.Linear / PEFT
        self.lora_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (self.lora_dropout(x) @ self.lora_A.T @ self.lora_B.T) * self.scaling

    @torch.no_grad()
    def merged(self) -> nn.Linear:
        """Plain nn.Linear with W + (alpha/r)·B·A."""
        lin = self.base
        lin.weight.add_((self.lora_B @ self.lora_A) * self.scaling)
        return lin


def _parent_and_attr(model: nn.Module, name: str):
    parent_name, _, attr = name.rpartition(".")
    return (model.get_submodule(parent_name) if parent_name else model), attr


def inject_lora(model: nn.Module,
                rank: int = 8,
                alpha: float = 16.0,
                dropout: float = 0.0,
                branches: Iterable[str] = ("rna_encoder", "wsi_encoder"),
                exclude: Iterable[str] = ("classifier",)) -> List[str]:
    """
    Replace every nn.Linear inside `branches` with a LoRALinear, in place. Skipped:
      - modules whose name contains an `exclude` token (ABMIL `classifier` is unused by CAMEL);
      - layers with min(in, out) <= rank, where a rank-r update is not low-rank (e.g. ABMIL attention_c, 384->1).
    Returns the names of the wrapped layers.
    """
    exclude = tuple(exclude)
    targets = [
        name for name, m in model.named_modules()
        if isinstance(m, nn.Linear)
        and name.split(".")[0] in set(branches)
        and not any(tok in name for tok in exclude)
        and min(m.in_features, m.out_features) > rank
    ]
    for name in targets:
        parent, attr = _parent_and_attr(model, name)
        setattr(parent, attr, LoRALinear(getattr(parent, attr), rank, alpha, dropout))
    return targets


def merge_lora(model: nn.Module) -> int:
    """Fold every LoRALinear back into a plain nn.Linear, in place. Returns the number merged."""
    names = [n for n, m in model.named_modules() if isinstance(m, LoRALinear)]
    for name in names:
        parent, attr = _parent_and_attr(model, name)
        setattr(parent, attr, getattr(parent, attr).merged())
    return len(names)
