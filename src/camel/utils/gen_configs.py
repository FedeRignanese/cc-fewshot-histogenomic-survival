# generate_configs.py

# NEW: 
# 1. The adapt_method_params filter drops only the other legacy block and keeps the shared recipes. 
# 2. Train-section fix: the per-strategy filter never ran (its guard "train" in cfg["train"] was never true), 
# and the filter itself would have dropped the shared keys -> Training run modes now keep the shared keys plus 
# the strategy's block(s) (direct / pretrain / meta / pretrain+meta); test keeps the shared keys only. 
# All sections are deep-copied: the loss override previously edited the caller's base_cfg in place 
# (e.g. an MM_Contrastive call left margin=0.3, lambda_cos=1.0 in the base config for the next model generated 
# by generate_all).
# 3. MM_Contrastive loss: lambda_cos / margin of the base config are kept when it sets lambda_cos > 0 (the
# defaults 1.0 / 0.3 only fill a base config without a contrastive weight). Before, the defaults always won,
# so the Exp04 MM_Contrastive test runs adapted with 1.0 / 0.3 instead of the checkpoints' 0.1 / 0.0 (PFL)
# and 0.1 / 0.3 (MeL).

"""generate_configs.py loads a single base.yaml and loops over:

- 2 tasks: survival vs classification
- 5 target cohorts (BRCA, BLCA, LUAD, OV, HNSC)
- 4 model variants (MM-Cox, MM-SurvCon, RNA-only, WSI-only)
- tweaks only the few fields that change
- writes all configs into configs/auto/…yaml"""

import copy
import yaml
import argparse
from pathlib import Path


MODEL_VARIANTS = {
    "MM": {
        "modalities": ["wsi", "rna"],
        "fusion": "concat",
        "lambda_cos": 0.0,
    },
    "MM_Contrastive": {
        "modalities": ["wsi", "rna"],
        "fusion": "concat",
        "lambda_cos": 1.0,
        "margin": 0.3,
    },
    "RNA_only": {
        "modalities": ["rna"],
    },
    "WSI_only": {
        "modalities": ["wsi"],
    },
}


def load_base_config(base_config_path: str) -> dict:
    with open(base_config_path) as f:
        return yaml.safe_load(f)


def define_loss_settings(task: str, model: str, base_loss: dict | None = None) -> dict:
    """
    Loss of the generated config.

    MM_Contrastive: the base config's train.loss.{lambda_cos, margin} are kept when it sets lambda_cos > 0
    (e.g. the Exp04 test configs carry the values each checkpoint was trained with: glad-sweep-2 0.1 / 0.0,
    good-sweep-4 0.1 / 0.3). Only a base config without a contrastive weight (lambda_cos missing or 0, e.g. the
    generic base.yaml used for sweeps) falls back to MODEL_VARIANTS defaults (1.0 / 0.3). Previously the
    defaults always overwrote the base config, so every MM_Contrastive test run adapted with 1.0 / 0.3.
    """
    info = {"type": "", "lambda_cos": 0.0, "margin": 0.0}

    if task == "classification":
        if model == "MM_Contrastive":
            raise ValueError("MM_Contrastive is not compatible with classification task")
        info["type"] = "classification"

    elif task == "survival":
        if model == "MM_Contrastive":
            info["type"] = "cox_contr"
            base_loss = base_loss or {}
            base_lam = float(base_loss.get("lambda_cos") or 0.0)
            if base_lam > 0:
                info["lambda_cos"] = base_lam
                info["margin"] = float(base_loss.get("margin") or 0.0)
            else:
                info["lambda_cos"] = float(MODEL_VARIANTS["MM_Contrastive"]["lambda_cos"])
                info["margin"] = float(MODEL_VARIANTS["MM_Contrastive"]["margin"])
        else:
            info["type"] = "cox"
    else:
        raise ValueError(f"Unknown task: {task}")

    return info



def generate_config(base_cfg: dict, target: str, task: str, model_name: str, learning_method: str, run_mode: str) -> dict:
    """Generate a single config for a target cohort and model variant.
    Args:
    - task: classification, survival
    - learning_method: meta, direct, pretrain, pretrain_meta
    - run_mode: sweep, train, test, train_test"""
    if model_name not in MODEL_VARIANTS:
        raise ValueError(f"Unknown model: {model_name}. Choose from {list(MODEL_VARIANTS.keys())}")

    loss_cfg = define_loss_settings(task, model_name, base_loss=(base_cfg.get("train") or {}).get("loss"))
    model_cfg = MODEL_VARIANTS[model_name]
    
    cfg = {k: copy.deepcopy(base_cfg[k]) for k in ("experiment", "data", "cohorts") if k in base_cfg}

    
    cfg["experiment"]["name"] = f"{model_name}_target_{target}"
    cfg["experiment"]["description"] = (f"{model_name} model, FIXED COHORTS evaluation with target {target}")

    cfg["data"]["slid_index_path"] = "/camel_nki_uu_mount/data/full_slid_table_surv_class.csv"
    cfg["cohorts"]["target"] = target
    cfg["task"] = task
    cfg["models"] = {}

    cfg["modalities"] = model_cfg["modalities"]
    cfg["models"]["fusion"] = model_cfg.get("fusion", "concat") if set(cfg["modalities"]) == {"wsi", "rna"} else None
   
    # Encoders to keep based on modality
    models_to_keep = [] 
    if "wsi" in cfg["modalities"]:
        models_to_keep.append("wsi_encoder") 
    if "rna" in cfg["modalities"]:
        models_to_keep.append("rna_encoder") 
    for enc_key in models_to_keep:
        cfg["models"][enc_key] = copy.deepcopy(base_cfg["models"][enc_key])
    cfg["models"]["surv_head"] = copy.deepcopy(base_cfg["models"]["surv_head"])

    # always present regardless of run_mode
    # cfg["train"] = {"source_val_ratio": copy.deepcopy(base_cfg["train"]["source_val_ratio"]),
    #                 "loss": copy.deepcopy(base_cfg["train"]["source_val_ratio"]),
    #                 }

    # ---- train section --------------------------------------------------------------------
    # train.{direct,pretrain,meta} are strategy blocks; every other train.* key (loss, num_workers,
    # checkpoint, source_val_ratio, ...) is shared. Training run modes keep the shared keys plus this
    # strategy's block(s); `test` keeps the shared keys only. Deep copies: base_cfg is never mutated.
    train_map = {
        "direct":        ["direct"],
        "pretrain":      ["pretrain"],
        "meta":          ["meta"],
        "pretrain_meta": ["pretrain", "meta"],
    }
    strategy_blocks = {b for blocks in train_map.values() for b in blocks}
    keep_blocks = set(train_map[learning_method]) if run_mode in ("sweep", "train", "train_test") else set()
    cfg["train"] = {k: copy.deepcopy(v) for k, v in base_cfg["train"].items()
                    if k not in strategy_blocks or k in keep_blocks}

    # loss override (on the copy)
    cfg["train"]["loss"]["_type"]      = loss_cfg["type"]
    cfg["train"]["loss"]["lambda_cos"] = float(loss_cfg["lambda_cos"])
    if model_name == "MM_Contrastive":
        cfg["train"]["loss"]["margin"] = float(loss_cfg["margin"])

    # ---- adaptation section: only needed when the target is evaluated ----------------------
    if run_mode in ("test", "train_test"):
        cfg["adaptation"] = copy.deepcopy(base_cfg.get("adaptation") or {})   # empty YAML key loads as None

    _adapt_method_map = {
    "meta":          "meta",       # adapts with K-step SGD
    "pretrain":      "finetune",   # adapts with epoch-based finetuning
    "pretrain_meta": "meta",       # meta-trained init → K-step SGD adaptation
    "direct":        "finetune",   # not used at test time but keep for reference
    }

    # Filter adaptation: keep all top-level keys, but within adapt_method_params
    # only keep the sub-dict matching this learning method's adaptation strategy
    if cfg.get("adaptation", {}).get("adapt_method_params"):
        # Drop only the OTHER legacy block; keep the new shared recipes (full, head, lp_ft, llrd)
        adapt_key = _adapt_method_map[learning_method]
        legacy = set(_adapt_method_map.values())
        all_adapt = cfg["adaptation"]["adapt_method_params"]
        cfg["adaptation"]["adapt_method_params"] = {
            k: v for k, v in all_adapt.items() if k == adapt_key or k not in legacy
        }

    return cfg

def save_config(cfg: dict, output_path: str) -> None:
    """Save a config dict to a YAML file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        yaml.safe_dump(cfg, f)
    print(f"✅ Wrote {output_path}")


def generate_all(
    base_cfg: dict,
    output_dir: str,
    target_cohorts: list[str],
    tasks: list[str] = ["survival", "classification"],
    models: list[str] | None = None,
) -> list[str]:
    """Generate and save configs for all target cohorts and models."""
    models = models or list(MODEL_VARIANTS.keys())
    output_dir = Path(output_dir)
    task_suffixes = {"classification": "class", "survival": "surv"}

    paths = []
    for task in tasks:
        for target in target_cohorts:
            for model_name in models:
                if task == "classification" and model_name == "MM_Contrastive":
                    print(f"⚠️ Skipping incompatible model {model_name} for classification task")
                    continue
                task_suffix = task_suffixes.get(task, task.upper())
                cfg = generate_config(base_cfg, target, task, model_name)
                out_path = output_dir / f"{model_name}_target_{target}_{task_suffix}.yaml"
                save_config(cfg, out_path)
                paths.append(str(out_path))

    return paths


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate configuration files for CAMEL experiments"
    )
    parser.add_argument(
        "--base_config",
        type=str,
        default="/camel_nki_uu_mount/CAMEL/src/camel/configs/base.yaml",
        help="Path to the base configuration YAML file",
    )
    parser.add_argument(
        "--exp_basename",
        type=str,
        default="expA",
        help="Base experiment name",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/camel_nki_uu_mount/CAMEL/src/camel/configs/auto",
        help="Directory to save generated configuration files",
    )
    parser.add_argument(
        "--models",
        default=["WSI_only", "RNA_only", "MM", "MM_Contrastive"],
        nargs="+",
        help="List of models space-separated (overrides config file models)",
    )
    parser.add_argument(
        "--tasks",
        default=["classification", "survival"],
        nargs="+",
        help="List of tasks space-separated (overrides config file tasks)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    base_cfg = load_base_config(args.base_config)

    print("All available cohorts:", base_cfg["cohorts"]["all"])
    print("Source cohorts:", base_cfg["cohorts"]["source"])
    print("Validation cohorts:", base_cfg["cohorts"]["validation"])

    target_cohorts = [
        c for c in base_cfg["cohorts"]["all"]
        if c not in base_cfg["cohorts"]["source"] + base_cfg["cohorts"]["validation"]
    ]
    print("Generating configs for target cohorts:", target_cohorts)

    output_dir = Path(args.output_dir) / args.exp_basename / "configs"

    generate_all(
        base_cfg=base_cfg,
        output_dir=output_dir,
        target_cohorts=target_cohorts,
        tasks=args.tasks,
        models=args.models,
    )