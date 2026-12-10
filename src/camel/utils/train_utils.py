import torch
import torch.nn as nn


ENCODER_BRANCHES = ("rna_encoder", "wsi_encoder")
HEAD_BRANCH = "surv_head"


def _layer_blocks(module: nn.Module):
    """
    Ordered (input -> output) list of (name, submodule) used as LLRD "layers".
    Encoders declare their own blocks via `layer_blocks()`; otherwise every submodule that
    directly owns parameters is one block (registration order ~ forward order).
    """
    if hasattr(module, "layer_blocks"):
        return module.layer_blocks()
    return [(n, m) for n, m in module.named_modules() if next(m.parameters(recurse=False), None) is not None]


def _get_layer_wise_param_groups(model: nn.Module, decay: float = 1.0):
    """
    Layer-wise LR decay (LLRD) from the output head outward: group at depth d gets lr * decay**d.

        Section 0: surv_head layers, output -> input            (depth 0, 1, ...)
        Section 1: rna_encoder / wsi_encoder layers in PARALLEL, output -> input:
                   the k-th layer from the top of each encoder shares the same depth.

    Example (decay=0.8, head=[200], RNA MLP=[5000,768], ABMIL):
        depth 0  surv_head.pred_head                                      1.000
        depth 1  surv_head.encoder.0                                      0.800
        depth 2  rna_encoder.encoder.3   | wsi_encoder...global_attn      0.640
        depth 3  rna_encoder.encoder.0   | wsi_encoder...patch_embed      0.512

    Frozen parameters are skipped. Trainable parameters not covered by any block (should not happen
    for MMSNet) are put in a final 'unassigned' group at the deepest (most conservative) depth.
    """
    groups, covered, depth = [], set(), 0

    def add(label, params, d):
        params = [p for p in params if p.requires_grad and id(p) not in covered]
        if params:
            covered.update(id(p) for p in params)
            groups.append({"params": params, "lr_scale": decay ** d, "_label": label, "_depth": d})

    # --- Section 0: prediction head (output -> input) ---
    head = getattr(model, HEAD_BRANCH, None)
    if head is not None:
        for name, block in reversed(_layer_blocks(head)):
            add(f"{HEAD_BRANCH}.{name}", block.parameters(), depth)
            depth += 1

    # --- Section 1: encoders in parallel (output -> input), one depth step per position ---
    encoders = {b: list(reversed(_layer_blocks(getattr(model, b))))
                for b in ENCODER_BRANCHES if getattr(model, b, None) is not None}
    for pos in range(max((len(v) for v in encoders.values()), default=0)):
        for branch, blocks in encoders.items():
            if pos < len(blocks):
                name, block = blocks[pos]
                add(f"{branch}.{name}", block.parameters(), depth)
        depth += 1

    # --- Safety net ---
    add("unassigned", model.parameters(), max(depth - 1, 0))
    return groups


def get_optimizer(model: nn.Module, opt_cfg: dict, logger=None) -> torch.optim.Optimizer:
    """
    Create optimizer from config. Supports LLRD via the 'lr_decay' key.
    If lr_decay < 1.0, uses layer-wise learning rates.
    Otherwise, flat lr across all parameters (original behavior).
    """
    name = opt_cfg.get('name', 'sgd').lower()
    lr = float(opt_cfg.get('lr'))
    wd = float(opt_cfg.get('weight_decay', 0.0))
    mom = float(opt_cfg.get('momentum', 0.0))
    betas = tuple(opt_cfg.get('betas') or (0.9, 0.999))  # handles null

    lr_decay = float(opt_cfg.get('lr_decay', 1.0))

    # --- Decide: flat params vs LLRD param groups ---
    if lr_decay < 1.0:
        params = _get_layer_wise_param_groups(model, lr_decay)
        if logger is not None:
            logger.info("LLRD enabled — layer-wise learning rates:")
            logger.info(f"  {'Layer':<55}  {'depth':>5}  {'lr_scale':>8}  {'lr':>10}  {'#params':>11}")
            for g in params:
                logger.info(f"  {g['_label']:<55}  {g['_depth']:>5}  {g['lr_scale']:>8.4f}  "
                            f"{lr * g['lr_scale']:>10.2e}  {sum(p.numel() for p in g['params']):>11,}")
        for g in params:
            g["lr"] = lr * g.pop("lr_scale")
            g["weight_decay"] = wd
            g.pop("_depth")
    else:
        if logger is not None:
            logger.info(f"LLRD disabled — flat lr={lr:.2e} across all parameters.")
        params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("No trainable parameters!")

    optimizers = {
        'sgd': lambda: torch.optim.SGD(params, lr=lr, weight_decay=wd, momentum=mom),
        'adam': lambda: torch.optim.Adam(params, lr=lr, weight_decay=wd, betas=betas),
        'adamw': lambda: torch.optim.AdamW(params, lr=lr, weight_decay=wd, betas=betas),
        'rmsprop': lambda: torch.optim.RMSprop(params, lr=lr, weight_decay=wd, momentum=mom),
        'adagrad': lambda: torch.optim.Adagrad(params, lr=lr, weight_decay=wd),
    }

    if name not in optimizers:
        raise ValueError(f"Unknown optimizer: '{name}'. Supported: {list(optimizers.keys())}")
    
    if logger is not None:
        logger.info(f"Optimizer: {name.upper()} | base_lr={lr:.2e} | wd={wd} | lr_decay={lr_decay}")


    return optimizers[name]()