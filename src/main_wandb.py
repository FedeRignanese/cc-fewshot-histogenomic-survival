#main_wand.py

# NEW:
# --adapt_method {full,head,lp_ft,llrd,lora,finetune,meta} and --adapt_config PATH, passed to 
# ExperimentRunner in single and sweep runs; W&B tag adapt:<method>; 
# the merged adaptation.* block logged to W&B config.
# - IBS metrics logged to W&B in test mode (train_test or test) if present in results.pkl
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

import os
import wandb
import pandas as pd
import multiprocessing as mp
import argparse
from pathlib import Path 
import yaml
import tempfile

import torch
from camel.experiment_runner_wandb import ExperimentRunner
from camel.utils.helpers import load_config, get_logger
from camel.training.adaptation import ADAPT_METHODS
from camel.utils.checkpoint_settings import assert_matches_checkpoint


# Scalar test keys sent to W&B. Bootstrap keys are present only for survival runs with adaptation.bootstrap enabled;
# list-valued keys (per rep / per episode) stay in results/test_results.pkl.
TEST_LOG_KEYS = (
    "test_ibs_base", "test_ibs_mean", "test_ibs_std", "test_ibs_delta",
    # paired bootstrap of Δ = C_adapted − C_base (slide level = test_metric_*, patient level = *_pt)
    "test_delta_n_boot",
    "test_delta", "test_delta_ci_lo", "test_delta_ci_hi", "test_delta_se", "test_delta_p",
    "test_delta_ci_pe_lo", "test_delta_ci_pe_hi", "test_delta_n_episodes_ci_above0", "test_delta_n_episodes_ci_below0",
    "test_delta_pt", "test_delta_pt_ci_lo", "test_delta_pt_ci_hi", "test_delta_pt_se", "test_delta_pt_p",
    "test_delta_pt_ci_pe_lo", "test_delta_pt_ci_pe_hi",
    # absolute C with bootstrap CI (same resamples)
    "test_metric_base_ci_lo", "test_metric_base_ci_hi", "test_metric_base_se",
    "test_metric_mean_ci_lo", "test_metric_mean_ci_hi", "test_metric_mean_se", "test_metric_mean_ci_pe_lo", "test_metric_mean_ci_pe_hi",
    "test_c_pt_base", "test_c_pt_base_ci_lo", "test_c_pt_base_ci_hi", "test_c_pt_base_se",
    "test_c_pt_mean", "test_c_pt_mean_ci_lo", "test_c_pt_mean_ci_hi", "test_c_pt_mean_se",
    "test_c_pt_mean_ci_pe_lo", "test_c_pt_mean_ci_pe_hi",
)


def wandb_test_payload(test_results: dict) -> dict:
    """W&B payload of the target-test results: grand means + every scalar key of TEST_LOG_KEYS that the run produced."""
    out = {
        "test_metric_mean":  float(test_results["test_metric_mean"]),
        "test_metric_std":   float(test_results["test_metric_std"]),
        "test_metric_base":  float(test_results["test_metric_base"]),
        "test_metric_delta": float(test_results["test_metric_mean"]) - float(test_results["test_metric_base"]),
    }
    out.update({k: float(test_results[k]) for k in TEST_LOG_KEYS if k in test_results})
    return out

_ARGS: dict = {}
ENTITY = os.environ.get("WANDB_ENTITY")     # None -> default entity of the logged-in account

# PROJECT = "CAMEL_WSI_Exp02"  # ← hardcoded for now, can be made an arg if needed

# LOGGER = get_logger(filepath = self.exp_dir / "logs"/ "experiments.log", logger = 'experiment_logger')

def _flatten_dict(d: dict, parent_key: str = '', sep: str = '.') -> dict:
    """Recursively flatten a nested dict into dot-notation keys.
    Example:
        {'train': {'meta': {'lr': 0.001}}} 
        → {'train.meta.lr': 0.001}
    """
    items = {}
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.update(_flatten_dict(v, new_key, sep=sep))
        else:
            items[new_key] = v
    return items

def _load_and_wandb_format_config(config_path: str) -> dict:
    """Load experiment config and flatten into dot-notation keys for wandb logging."""
    exp_cfg = load_config(config_path)
    if not isinstance(exp_cfg, dict):
        return {}                        # ← guard: completely empty/broken YAML

    flat = {"modalities": str(exp_cfg.get("modalities", [])),
            "task": exp_cfg.get("task"),}  # cast list → str for wandb
    for prefix in ("experiment", "cohorts", "models", "train", "adaptation"):
        subtree = exp_cfg.get(prefix) or {}
        flat.update(_flatten_dict(subtree, parent_key=prefix))

    return {k: (str(v) if isinstance(v, list) else v) for k, v in flat.items()}


def _adapt_overrides(adapt_method: str = None) -> dict:
    """--adapt_method -> dot-notation override of adaptation.method (None keeps the config / legacy default)."""
    return {"adaptation.method": adapt_method} if adapt_method else {}


def _parse_sweep_batch_sizes(s: str):
    """ Parse batch sizes from "out:inn" string format of sweep_cfg 
    to separate integers, handling "null" for inn batch size"""
    out, inn = s.split(":")
    return int(out), (None if inn.lower() == "null" else int(inn))


            

def build_cfg_overrides(learning_method, sweep_cfg) -> dict:
    """Build config overrides for the experiment based on the sweeped hyperparameters and learning method."""

    _OVERRIDE_BUILDERS = {
    "meta":          _build_meta_overrides,
    "pretrain":      _build_pretrain_overrides,
    "direct":        _build_direct_overrides,
    "pretrain_meta": _build_pretrain_meta_overrides,
    }
    
    builder = _OVERRIDE_BUILDERS.get(learning_method)
    if builder is None:
        raise ValueError(f"No override builder for learning_method='{learning_method}'")
    
    overrides = builder(sweep_cfg)
    overrides["learning_method"] = learning_method  # always include learning method in overrides for logging
    return overrides

def _build_meta_overrides(sweep_cfg) -> dict:
    batch_sizes = _parse_sweep_batch_sizes(sweep_cfg.batch_sizes) if hasattr(sweep_cfg, "batch_sizes") else (None, None)
    batch_size_out, batch_size_inn = batch_sizes

    overrides = _build_contrastive_overrides(sweep_cfg)
    if hasattr(sweep_cfg, "task_sampling_mode"): overrides["train.meta.task_sampling_mode"]= sweep_cfg.task_sampling_mode
    if batch_size_out is not None: overrides["train.meta.batch_size_out"] = batch_size_out
    if batch_size_inn is not None: overrides["train.meta.batch_size_inn"] = batch_size_inn
    if hasattr(sweep_cfg, "k_steps_inn"): overrides["train.meta.k_steps_inn"] = int(sweep_cfg.k_steps_inn)
    if hasattr(sweep_cfg, "optimizer_inner__lr"): overrides["train.meta.optimizer.inner.lr"] = float(sweep_cfg.optimizer_inner__lr)
    if hasattr(sweep_cfg, "optimizer__outer__lr"): overrides["train.meta.optimizer.outer.lr"] = float(sweep_cfg.optimizer__outer__lr)
    return overrides

def _build_contrastive_overrides(sweep_cfg) -> dict:
    overrides = {}
    if hasattr(sweep_cfg, "loss__lambda_cos"): overrides["train.loss.lambda_cos"] = float(sweep_cfg.loss__lambda_cos)
    if hasattr(sweep_cfg, "loss__margin"): overrides["train.loss.margin"] = float(sweep_cfg.loss__margin)
    return overrides

def _build_pretrain_overrides(sweep_cfg) -> dict:
    overrides = _build_contrastive_overrides(sweep_cfg)
    if hasattr(sweep_cfg, "lr"):                    overrides["train.pretrain.optimizer.lr"]            = float(sweep_cfg.lr)
    if hasattr(sweep_cfg, "weight_decay"):          overrides["train.pretrain.optimizer.weight_decay"]  = float(sweep_cfg.weight_decay)
    if hasattr(sweep_cfg, "batch_size_accum"):      overrides["train.pretrain.batch_size_accum"]        = int(sweep_cfg.batch_size_accum)
    if hasattr(sweep_cfg, "surv_head__layer_sizes"): overrides["models.surv_head.layer_sizes"]          = [int(x) for x in sweep_cfg.surv_head__layer_sizes]
    if hasattr(sweep_cfg, "surv_head__activation"): overrides["models.surv_head.activation"]            = sweep_cfg.surv_head__activation
    if hasattr(sweep_cfg, "rna_encoder__layer_sizes"): overrides["models.rna_encoder.layer_sizes"]      = [int(x) for x in sweep_cfg.rna_encoder__layer_sizes]
    if hasattr(sweep_cfg, "rna_encoder__activation"): overrides["models.rna_encoder.activation"]        = sweep_cfg.rna_encoder__activation
    if hasattr(sweep_cfg, "rna_encoder__dropout"): overrides["models.rna_encoder.dropout"]              = float(sweep_cfg.rna_encoder__dropout)

    return overrides


def _build_direct_overrides(sweep_cfg) -> dict:
    overrides = _build_contrastive_overrides(sweep_cfg)
    if hasattr(sweep_cfg, "lr"):                    overrides["train.direct.optimizer.lr"]           = float(sweep_cfg.lr)
    if hasattr(sweep_cfg, "weight_decay"):          overrides["train.direct.optimizer.weight_decay"] = float(sweep_cfg.weight_decay)
    if hasattr(sweep_cfg, "batch_size_accum"):      overrides["train.direct.batch_size_accum"]       = int(sweep_cfg.batch_size_accum)
    if hasattr(sweep_cfg, "surv_head__layer_sizes"): overrides["models.surv_head.layer_sizes"]       = [int(x) for x in sweep_cfg.surv_head__layer_sizes]
    if hasattr(sweep_cfg, "surv_head__dropout"):    overrides["models.surv_head.dropout"]            = float(sweep_cfg.surv_head__dropout)
    if hasattr(sweep_cfg, "surv_head__activation"): overrides["models.surv_head.activation"]         = sweep_cfg.surv_head__activation
    return overrides


def _build_pretrain_meta_overrides(sweep_cfg) -> dict:
    batch_sizes = _parse_sweep_batch_sizes(sweep_cfg.batch_sizes) if hasattr(sweep_cfg, "batch_sizes") else (None, None)
    batch_size_out, batch_size_inn = batch_sizes

    overrides = {}
    if hasattr(sweep_cfg, "pretrain_lr"):           overrides["train.pretrain.optimizer.lr"]        = float(sweep_cfg.pretrain_lr)
    if hasattr(sweep_cfg, "pretrain_batch_size_accum"): overrides["train.pretrain.batch_size_accum"] = int(sweep_cfg.pretrain_batch_size_accum)
    if hasattr(sweep_cfg, "pretrain_n_epochs"):     overrides["train.pretrain.n_epochs"]            = int(sweep_cfg.pretrain_n_epochs)
    if hasattr(sweep_cfg, "task_sampling_mode"):    overrides["train.meta.task_sampling_mode"]      = sweep_cfg.task_sampling_mode
    if batch_size_out is not None:                  overrides["train.meta.batch_size_out"]          = batch_size_out
    if batch_size_inn is not None:                  overrides["train.meta.batch_size_inn"]          = batch_size_inn
    if hasattr(sweep_cfg, "lr_inner"):              overrides["train.meta.optimizer.inner.lr"]      = float(sweep_cfg.lr_inner)
    if hasattr(sweep_cfg, "lr_outer"):              overrides["train.meta.optimizer.outer.lr"]      = float(sweep_cfg.lr_outer)
    if hasattr(sweep_cfg, "k_steps_inn"):           overrides["train.meta.k_steps_inn"]             = int(sweep_cfg.k_steps_inn)
    return overrides

def _checkpoint_provenance(ckpt_dir):
    """Training settings of the run that produced the checkpoint (its saved config next to checkpoints/)."""
    run_dir = Path(ckpt_dir).parent                      # .../sweep/<sweep_run>/checkpoints -> .../sweep/<sweep_run>
    info = {"ckpt.run_name": run_dir.name, "ckpt.dir": str(ckpt_dir)}
    cfgs = sorted((run_dir / "configs").glob("*_config.yaml"))
    if cfgs:
        c = yaml.safe_load(cfgs[-1].read_text())
        meta = (c.get("train") or {}).get("meta") or {}
        info["ckpt.task_sampling_mode"] = meta.get("task_sampling_mode")
        info["ckpt.loss.lambda_cos"] = ((c.get("train") or {}).get("loss") or {}).get("lambda_cos")
        info["ckpt.loss.margin"] = ((c.get("train") or {}).get("loss") or {}).get("margin")
        inner = (meta.get("optimizer") or {}).get("inner") or {}
        info["ckpt.meta.k_steps_inn"] = meta.get("k_steps_inn")
        info["ckpt.meta.inner_lr"] = inner.get("lr")
    return info


def _run_exp_sweep_f():
    args = _ARGS

    with wandb.init() as run:
        wandb_cfg = wandb.config    # params in sweep_config that have been sweeped for this run
        # Experiment setting
        learning_method = args["learning_method"]
        exp_config_path = args["config_path"]

        # Build complete config (base + sweep overrides)
        cfg_overrides = build_cfg_overrides(learning_method, wandb_cfg)     # params that will be overridden in exp-specific config with sweep_params correctly formatted
        cfg_overrides.update(_adapt_overrides(args.get("adapt_method")))   # shared adaptation method (DL sweeps evaluate on target)
        exp_cfg = _load_and_wandb_format_config(exp_config_path)            # init exp_config with base_config 
        exp_cfg.update(cfg_overrides)                                       # override with sweeped hyperparameters 
        wandb.config.update(exp_cfg, allow_val_change=True)                 # update wandb.config with the final exp config
        
        # mode = "train_test" if learning_method == "direct" else "train"
        
        # ExpRunner loads data, builds model and learner based on the config
        runner = ExperimentRunner(
            config_path = exp_config_path,
            # basename = f"{args['basename']}/{args['sweep_group_name']}/sweep/{run.name}",
            basename = f"{args['basename']}/sweep/{run.name}",
            learning_method = learning_method,
            mode = "train_test" if learning_method == "direct" else "train",  # for direct learning, mode is still train_test because we want to run both phases in one go; 
            checkpoint_dir = args["checkpoint_dir"],
            output_base_dir = args["output_dir"],
            config_overrides = cfg_overrides,
            adapt_config_path = args.get("adapt_config"),
            wandb_run = run,
        )

        model = runner.build_model()
        learner = runner.init_learner(model)


        if learning_method == "direct":
            # Direct has no source training phase — run full train+test on target
            trained_model, test_results, val_metric = runner.run(model, learner, learning_method, mode="train_test")
            
            if test_results is not None:
                run.log(wandb_test_payload(test_results))
            
        else:
            # Train on source only, then eval on val — target never touched        
            trained_model, _, val_metric = runner.run(model, learner, learning_method, mode="train")
            run.log({
                "val_metric":  float(val_metric),
                "run_exp_dir": str(runner.exp_dir),
            })


def _agent_worker(sweep_id: str, gpu_id: int, project: str, args_dict: dict):
    """Picklable entry point function for each mp.Process."""
    # Store set of args in global variable to be accessible by _run_experiment without passing arguments 
    # (wandb.agent() requires a no-arg function, so we can't pass args_dict directly to _run_experiment) 
    global _ARGS          # init global variable
    _ARGS = args_dict     # populate with args_dict 
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    wandb.agent(sweep_id, function=_run_exp_sweep_f, project=project)


def _parse_args():
    parser = argparse.ArgumentParser(description="Experiment Sweeper")
    
    parser.add_argument('--project_name', type=str, default='CAMEL')
    parser.add_argument(
        '--run_mode', type=str, required=True,
        choices=['sweep', 'train', 'train_test', 'test'],
        help=(
            "sweep      – wandb hyperparameter sweep (train on source, eval on val)\n"
            "train      – single run, train only (no target eval)\n"
            "train_test – single run, train + evaluate on target\n"
            "test       – evaluate a saved checkpoint on the target cohort"
        ),
    )
    # Mutually exclusive: pre-built config file OR base config + identifiers
    config_group = parser.add_mutually_exclusive_group(required=True)
    config_group.add_argument('--base_config_path', type=str, help="Path to base config; experiment config is generated on-the-fly")
    config_group.add_argument('--exp_config_path',  type=str, help="Path to a pre-generated experiment-specific config YAML")
    # Required only when using --base_config_path, to generate experiment config on-the-fly
    parser.add_argument('--target_cohort', type=str, default=None)
    parser.add_argument('--model', type=str, default=None, choices=['MM', 'MM_Contrastive', 'RNA_only', 'WSI_only'])
    parser.add_argument('--task', type=str, default='survival', choices=['survival', 'classification'])
    
    # Others
    parser.add_argument('--sweep_config', type=str, default=None, help="Path to sweep YAML (required for --run_mode sweep)")
    # Experiment-specific settings
    parser.add_argument('--basename', type=str, default='sweep', help="Base name for the experiment")
    parser.add_argument('--learning_method', type=str, default='meta', choices=['meta', 'direct', 'pretrain', 'pretrain_meta'])
    # Target adaptation (same recipe for every learning method)
    parser.add_argument('--adapt_method', type=str, default=None, choices=list(ADAPT_METHODS),
                        help="Overrides adaptation.method. Unset: config value, else legacy default (pretrain->finetune, meta->meta, direct->train.direct loop)")
    parser.add_argument('--adapt_config', type=str, default=None,
                        help="YAML deep-merged into cfg['adaptation'] (shared recipes, e.g. configs/adaptation/adapt_methods.yaml)")
    # parser.add_argument('--mode', type=str, default='train_test', choices=['train', 'test', 'train_test'])
    
    # Directories
    parser.add_argument('--checkpoint_dir', type=str, default=None, help="Directory with *.pt checkpoints (required for --run_mode test)")
    parser.add_argument('--output_dir', type=str, default='./myexperiments')
    # Options for parallel execution
    parser.add_argument('--n_parallel', type=int, default=None, help="Number of parallel wandb agents (sweep mode only)")
    
    args = parser.parse_args()

    # ---- Validation ----
    if args.base_config_path and not all([args.target_cohort, args.model]):
        parser.error("--base_config_path requires --target_cohort and --model")
 
    if args.run_mode == 'sweep' and args.sweep_config is None:
        parser.error("--run_mode sweep requires --sweep_config")
 
    if args.run_mode == 'test' and args.checkpoint_dir is None:
        parser.error("--run_mode test requires --checkpoint_dir")
    
    return args


class WandbCaller:

    def __init__(self, wandb_api_key: str, args):
        self.wandb_api_key = wandb_api_key
        # console args 
        self.args = args                                
        self.sweep_config_path = args.sweep_config      # sweep config defining hyperparameters to sweep over
        self.n_parallel = args.n_parallel
        self.project = args.project_name          # ← add this

        # experiment-specific config generation/loading
        if self.args.base_config_path:
            # Generate experiment-specific config and save it so ExperimentRunner
            # always receives a plain file path — no dict plumbing needed
            from camel.utils.gen_configs import generate_config, load_base_config

            base_cfg = load_base_config(self.args.base_config_path)
            try:
                exp_cfg  = generate_config(
                    base_cfg   = base_cfg,
                    target     = args.target_cohort,
                    task       = args.task,
                    model_name = args.model,
                    learning_method = args.learning_method,
                    run_mode = args.run_mode
                )
            except ValueError as e:
                # Classification task cannot be run with MM_Contrastive model, 
                # because contrastive pretraining is only implemented for survival task 
                print(f"Skipping incompatible config: {e}")
                self._tmp = None
                self.exp_config_path = None
                self.sweep_name = None
                return   # exit __init__ early, main() must check this

            # Write to a named temp file — ExperimentRunner reads it and saves
            # its own copy inside the experiment directory via setup_experiment_dir
            self._tmp = tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False)
            yaml.safe_dump(exp_cfg, self._tmp)
            self._tmp.close()

            self.exp_config_path = self._tmp.name
            #self.model_target_exp_basename = f"{self.args.model}_target_{self.args.target_cohort}"
        else:
            self._tmp = None
            self.exp_config_path = self.args.exp_config_path
            #self.model_target_exp_basename = Path(self.args.exp_config_path).stem
        self.model_target_exp_basename = f"{self.args.model}_target_{self.args.target_cohort}"
        
    def sweep(self):
        if self.exp_config_path is None:
            print("No valid config — nothing to run.")
            return
              
        # try/finally ensures the temp file is deleted even if the sweep crashes
        try:
            if self.wandb_api_key:                      # no key: run with WANDB_MODE=offline
                wandb.login(key=self.wandb_api_key)

            sweep_config = load_config(self.sweep_config_path)
            sweep_config["name"] = self.model_target_exp_basename                      # e.g. "WSI_only_target_TCGA-BRCA"
            sweep_id = wandb.sweep(sweep_config, project=self.project, entity=ENTITY)
            print(f"Sweep created: {self.project}/{sweep_id}")

            n_gpus   = torch.cuda.device_count() or 1
            n_agents = min(self.n_parallel or n_gpus, n_gpus)
            print(f"Launching {n_agents} agent(s) across {n_gpus} GPU(s)")
            
            # old sweep_args: console and sweep config args that need to be passed to the agent worker and ultimately to ExperimentRunner; 
            # these are not the same as wandb.config (populatedafter the sweep starts)
            args_to_sweep = {
                            "config_path": str(self.exp_config_path),
                            "basename": self.args.basename,
                            "learning_method": self.args.learning_method,
                            # Directories
                            "checkpoint_dir": self.args.checkpoint_dir,
                            "output_dir": self.args.output_dir,
                            # Adaptation (shared recipes)
                            "adapt_method": self.args.adapt_method,
                            "adapt_config": self.args.adapt_config,
                            # Wandb
                            "sweep_group_name": self.model_target_exp_basename,                            
                        }
            
            # --- Phase 1: run sweep agents ---
            if n_agents == 1:
                _agent_worker(sweep_id, gpu_id=0, project=self.project, args_dict=args_to_sweep)
            else:
                processes = [
                    mp.Process(
                        target=_agent_worker,
                        args=(sweep_id, gpu_id, self.project, args_to_sweep),
                        daemon=False
                    )
                    for gpu_id in range(n_agents)
                ]
                for p in processes: p.start()
                for p in processes: p.join()

                for p in processes:
                    if p.exitcode != 0:
                        raise RuntimeError(f"Sweep agent PID {p.pid} failed with exit code {p.exitcode}")

            print("Sweep complete.")

        finally:
            # the temp file is deleted after p.join(), i.e. after all agents have finished reading the config
            # (parent waits for all children to finish before cleanup)
            if self._tmp is not None:
                try:
                    Path(self._tmp.name).unlink(missing_ok=True)
                except Exception as e:
                    print(f"Warning: could not delete temp config file {self._tmp.name}: {e}")

    def run_single(self):
        """Single run without sweep machinery (train / train_test / test)."""
        args = self.args

        if args.run_mode == "test" and args.checkpoint_dir is None:
            raise ValueError("--run_mode test requires --checkpoint_dir")

        if self.wandb_api_key:                      # no key: run with WANDB_MODE=offline
            wandb.login(key=self.wandb_api_key)

        with wandb.init(
            project = self.project,
            entity  = ENTITY,
            group   = self.model_target_exp_basename,  # e.g. "WSI_only_target_TCGA-BRCA"
            config  = _load_and_wandb_format_config(self.exp_config_path),
            tags    = [args.run_mode, args.learning_method, args.task] + ([f"adapt:{args.adapt_method}"] if args.adapt_method else []),
        ) as run:

            if args.checkpoint_dir:
                prov = _checkpoint_provenance(args.checkpoint_dir)
                run.config.update(prov, allow_val_change=True)
                if prov.get("ckpt.task_sampling_mode"):
                    run.tags = tuple(run.tags or ()) + (f"sampling:{prov['ckpt.task_sampling_mode']}",)

            runner = ExperimentRunner(
                config_path     = self.exp_config_path,
                #basename        = f"{args.basename}/{self.model_target_exp_basename}/{args.run_mode}/{run.name}",
                basename        = f"{args.basename}/{args.run_mode}/{self.model_target_exp_basename}/{run.name}",
                learning_method = args.learning_method,
                mode            = args.run_mode,
                checkpoint_dir  = args.checkpoint_dir,
                output_base_dir = args.output_dir,
                config_overrides  = _adapt_overrides(args.adapt_method),
                adapt_config_path = args.adapt_config,
                wandb_run       = run,
            )
            
            # Log run-level metadata 
            run.config.update({
                "run_mode":       args.run_mode,
                "learning_method": args.learning_method,
            }, allow_val_change=True)
            # Log the adaptation block actually used (after --adapt_config / --adapt_method)
            adapt_flat = _flatten_dict(runner.cfg.get("adaptation") or {}, parent_key="adaptation")
            run.config.update({k: (str(v) if isinstance(v, list) else v) for k, v in adapt_flat.items()}, allow_val_change=True)
            # Always record the adaptation method actually used (explicit --adapt_method/config, or legacy default)
            if args.run_mode in ("test", "train_test"):
                run.config.update({"adaptation.method_used":   runner.adapt_method,
                                   "adaptation.method_source": runner.adapt_method_source}, allow_val_change=True)
                if f"adapt:{runner.adapt_method}" not in (run.tags or ()):
                    run.tags = tuple(run.tags or ()) + (f"adapt:{runner.adapt_method}",)
                print(f"[CAMEL] Adaptation method: {runner.adapt_method}  [source: {runner.adapt_method_source}]")

            # Stop before any compute if the loss or the meta inner loop differs from the checkpoint's training
            # run (contrastive lambda_cos / margin; adapt_method_params.meta vs train.meta inner loop)
            if args.checkpoint_dir and args.run_mode in ("test", "train_test"):
                assert_matches_checkpoint(runner.cfg, args.checkpoint_dir, runner.adapt_method,
                                          where=f"{args.model} | {args.learning_method} | {args.target_cohort}")

            model  = runner.build_model()
            learner = runner.init_learner(model)
            trained_model, test_results, best_val_metric = runner.run(model=model, learner=learner)

            
            if args.run_mode in ("train_test", "test") and test_results is not None:
                run.log(wandb_test_payload(test_results))



if __name__ == "__main__":

    mp.set_start_method("spawn", force=True)

    args = _parse_args()

    wandb_caller = WandbCaller(wandb_api_key=os.environ.get("WANDB_API_KEY"), args=args)


    if args.run_mode == "sweep":
        wandb_caller.sweep()
    else:
        wandb_caller.run_single()