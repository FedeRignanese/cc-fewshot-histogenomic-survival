# experiment_runner_wandb.py

# NEW:
# adapt_config_path argument; load_config deep-merges it into cfg['adaptation']
# before overrides; _apply_config_overrides creates missing intermediate keys.
import os
import yaml
import json
import shutil
import socket
import sys
from datetime import datetime
from pathlib import Path
import torch
import pandas as pd

from camel.dataset.MMSlideDset import MMSlideDset
from camel.dataset.adapters import RNAAdapter, WSIAdapter
from camel.training.adaptation import resolve_adapt_method
from camel.utils.helpers import set_seed, get_logger, get_params_summary # results_to_dataframe, extract_cindex_res, 
from camel.mymodels.encoders import MLP, MILEncoder
from camel.mymodels.multimodal import MMSNet
from camel.data.check_wsi_embeddings import find_missing_wsi




class ExperimentRunner:
    """Handles experiment setup, execution, and output organization for:
    - meta-learning
    - direct supervised learning
    - supervised pre-training +/- fine tuning
    """
    
    def __init__(self,
                 config_path: str,
                 basename: str = "exp", 
                 learning_method: str = 'meta', 
                 mode: str = 'train_test', 
                 # Directories
                 checkpoint_dir: str = None,  
                 output_base_dir: str = "./myexperiments", 
                 # Wandb sweep support
                 config_overrides: dict = None,     # for wandb sweeps: override config values with sweep values
                 adapt_config_path: str = None,     # shared adaptation recipes, merged into cfg['adaptation']
                 wandb_run=None
                 ):
        """
        Args:
            config_path: Path to configuration YAML file
            learning_method: Learning method ('meta', 'direct', 'pretrain')
            mode: Operation mode ('train', 'test', 'train_test', 'generate_target_episodes')
            checkpoint_path: Path to checkpoint for inference (required for 'test' mode)
            output_base_dir: Base directory for experiment outputs
        Steps:
        - init ExperimentRunner
        - build model
        - init learner 
        - run experiment (train/test) based on mode and learning method
        """
        # Load configuration
        self.config_path = config_path
        self.cfg = self.load_config(config_path, config_overrides, adapt_config_path) 
        self.task = self.cfg.get('task', 'survival')  
        self.learning_method = learning_method
        # Adaptation method actually used on the target (explicit or legacy default) + where it came from
        self.adapt_method, self.adapt_method_source = resolve_adapt_method(
            self.cfg.get('adaptation'), learning_method=self.learning_method, source=self._adapt_method_origin)
        self.mode = mode
        self.checkpoint_dir = checkpoint_dir
        # Base output directory
        self.exp_base_output_dir = Path(output_base_dir) / basename
        # Modality: multimodal vs rna vs wsi
        self._set_data_modality(self.cfg['modalities']) 
        
        # Cohorts — set explicitly from config
        self.source_cohorts = self.cfg['cohorts'].get('source', []) or []
        self.val_cohorts = self.cfg['cohorts'].get('validation', []) or []
        self.test_cohort = self.cfg['cohorts'].get('target')          # single cohort or None
        
        # Setup experiment directory
        self.wandb_run = wandb_run   
        self.exp_dir = self.setup_experiment_dir()
        # Setup logger
        self.logger = get_logger(filepath = self.exp_dir / "logs"/ "experiments.log", logger = 'experiment_logger')
        self._log_experiment_info()

        # Global rng
        # if no Generator is passed, create one from config seed
        self.base_seed = int(self.cfg.get('experiment', {}).get('seed', 0))
        self.global_rng = set_seed(self.base_seed)  # returns Generator
        

        # ---------------- Data loading and episode setup ----------------
        self.logger.info("▶︎▶︎▶︎ Loading data & splitting in source, validation, and target cohorts...")

        self.source_df, self.val_df, self.target_df = self.load_split_data(df_path = self.cfg['data']['slid_index_path'],
                                                                        source_cohorts=self.source_cohorts, 
                                                                        val_cohorts=self.val_cohorts,
                                                                        val_ratio=self.cfg['train']['source_val_ratio'],
                                                                        target_cohort=self.test_cohort)
        if self.modality in ("wsi", "multimodal"):
            self.source_df, self.val_df, self.target_df = self._check_wsi_files(self.source_df, self.val_df, self.target_df)

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        



    def _apply_config_overrides(self, cfg: dict, overrides: dict):
        """Dot-notation config overrides. E.g. 'train.meta.batch_size_out' -> 200"""
        for key_path, value in overrides.items():
            keys = key_path.split('.')
            node = cfg
            for k in keys[:-1]:
                node = node.setdefault(k, {})
            node[keys[-1]] = value

        return cfg

    @staticmethod
    def _deep_merge(base: dict, update: dict) -> dict:
        """Recursively merge `update` into `base` (update wins)."""
        for k, v in update.items():
            base[k] = ExperimentRunner._deep_merge(base.get(k) or {}, v) if isinstance(v, dict) else v
        return base

    def load_config(self, path: str = None, config_overrides: dict = None, adapt_config_path: str = None):
        """
        Load the experiment YAML. Optionally deep-merge a shared adaptation file into cfg['adaptation']
        (single source of truth for the adaptation recipes across DL / PFL / MeL runs), then apply
        dot-notation overrides (sweeps, --adapt_method).
        """
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Config file not found: {path}")
        with open(path, 'r') as f:
            cfg = yaml.safe_load(f)

        # Track where adaptation.method comes from (last writer wins, same order as below)
        self._adapt_method_origin = None
        if (cfg.get('adaptation') or {}).get('method'):
            self._adapt_method_origin = f"experiment config ({path})"

        if adapt_config_path:
            with open(adapt_config_path, 'r') as f:
                adapt_file = yaml.safe_load(f) or {}
            cfg['adaptation'] = self._deep_merge(cfg.get('adaptation') or {}, adapt_file)
            if adapt_file.get('method'):
                self._adapt_method_origin = f"--adapt_config ({adapt_config_path})"
        if config_overrides:
            cfg = self._apply_config_overrides(cfg, config_overrides)
            if config_overrides.get('adaptation.method'):
                self._adapt_method_origin = "--adapt_method (command line)"
        return cfg

    def _create_subdirs(self, base_dir, mode='train'):
        """Create subdirectories for experiment outputs. 
        Args:
            base_dir: Base directory path
            mode: 'train' or 'test' or 'episodes'
        """
        (base_dir / "logs").mkdir(parents=True, exist_ok=True)
        (base_dir / "configs").mkdir(parents=True, exist_ok=True)
    
        if mode in ['train', 'train_test']:
            (base_dir / "checkpoints").mkdir(parents=True, exist_ok=True)   # empty in train mode
        if mode in ['test', 'train_test']:    
            results_dir = base_dir / "results"
            results_dir.mkdir(parents=True, exist_ok=True)   

    def setup_experiment_dir(self):
        """Create organized experiment output directory with timestamp."""
        
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.exp_name = self.cfg['experiment'].get('name', 'unnamed_exp')
        

        # Create directory structure: myexperiments/learning_method/exp_name/mode/subfolders
        exp_dir = self.exp_base_output_dir #/ 'res' / self.exp_name / self.mode / self.learning_method 
        exp_dir.mkdir(parents=True, exist_ok=True)

        if self.mode == 'train':
            self._create_subdirs(exp_dir, mode='train')
        elif self.mode == 'test':
            self._create_subdirs(exp_dir, mode='test')
        elif self.mode == 'train_test':
            self._create_subdirs(exp_dir, mode='train_test')
        else:
            raise ValueError(f"Invalid mode: {self.mode}. Must be 'train', 'test', 'train_test'")
        
        dir_name = self.exp_base_output_dir
        run_name = self.wandb_run.name if self.wandb_run else "local"
        with open(exp_dir / "configs" / f"{run_name}_config.yaml", "w") as f:
            yaml.dump(self.cfg, f, default_flow_style=False, sort_keys=False)
        
        # Save experiment metadata
        metadata = {
            'timestamp': self.timestamp,
            'mode': self.mode,
            'config_path': str(self.config_path),
            'command_line': ' '.join(sys.argv)
        }

        metadata['learning_method'] = self.learning_method
        metadata['adapt_method'] = self.adapt_method
        metadata['adapt_method_source'] = self.adapt_method_source
        metadata['checkpoint_dir'] = str(self.checkpoint_dir) if self.checkpoint_dir else None
        
        with open(exp_dir / "metadata.json", 'w') as f:
            json.dump(metadata, f, indent=2)
        
        return exp_dir

    def _set_data_modality(self, data_modalities):
        "Set self.modality based on config modalities"
        # assume YAML has things like: ["rna", "wsi"], ["rna"], ["wsi"]
        if set(data_modalities) == {"rna", "wsi"}:
            self.modality = "multimodal"
        elif data_modalities == ["rna"]:
            self.modality = "rna"
        elif data_modalities == ["wsi"]:
            self.modality = "wsi"
        else:
            raise ValueError( f"Non valid modalities {data_modalities} in config file. Accepted: ['rna'], ['wsi'], or ['rna','wsi']")
    
    # Fix _log_experiment_info — was referencing non-existent attributes:
    def _log_experiment_info(self):
        self.logger.info("ExperimentRunner initialized:")
        self.logger.info(f"   - RUN MODE: {self.mode}")
        self.logger.info(f"   - LEARNING METHOD: {self.learning_method}")
        self.logger.info(f"   - ADAPTATION METHOD: {self.adapt_method}  [source: {self.adapt_method_source}]")
        self.logger.info(f"   - EXPERIMENT NAME: {self.exp_name}")
        self.logger.info(f"   - MODALITY: {self.modality}")
        self.logger.info(f"   - COHORTS:")
        self.logger.info(f"       - Source: {self.source_cohorts}")
        self.logger.info(f"       - Validation: {self.val_cohorts}")
        self.logger.info(f"       - Test/target: {self.test_cohort}")

        self.logger.info(f"   - EXP. DIRECTORY: {self.exp_dir}")    


    def _build_dataset(self, df):
        """Build dataset from index dataframe."""
        rna_adapter = wsi_adapter = None
        use_modalities = ()
        
        if self.modality in ['multimodal', 'rna']:
            rna_adapter = RNAAdapter(self.cfg['data']['rna']['master_df'])
            use_modalities += ('rna',)
        if self.modality in ['multimodal', 'wsi']:
            wsi_adapter = WSIAdapter(self.cfg['data']['wsi']['master_paths_df'])
            use_modalities += ('wsi',)
        
        return MMSlideDset(df, rna_adapter, wsi_adapter, use_modalities, self.task, label_col="pathway_label")
    

    def build_model(self):
        """Build multimodal survival model. Needs df to infer input dimensions for each modality."""
        
        input_dims = self._get_data_input_dims(self.source_df) # Input dimensions for each modality (rna: 14315, wsi:768)

        # RNA encoder
        rna_enc = None
        if self.modality in ["multimodal", "rna"]:
            rna_cfg = self.cfg['models']['rna_encoder']
            rna_enc = MLP(
                in_dim = input_dims['rna'],
                layer_sizes = rna_cfg['layer_sizes'],
                activation = rna_cfg.get('activation', 'relu'),
                dropout = rna_cfg.get('dropout', 0.0),
                weight_init = rna_cfg.get('weight_init', 'xavier_normal'))

        # WSI encoder
        wsi_enc = None
        if self.modality in ["multimodal", "wsi"]:
            wsi_cfg = self.cfg['models']['wsi_encoder']
            wsi_enc = MILEncoder(
                mil_name = wsi_cfg['name'],
                num_classes = wsi_cfg['num_classes'],
                mil_pretrained = bool(wsi_cfg.get('mil_pretrained', False)),
                freeze_backbone = bool(wsi_cfg.get('freeze_backbone', False)))
            
        # Full survival model
        head_cfg = self.cfg['models']['surv_head']
        model = MMSNet(
            rna_enc, 
            wsi_enc, 
            fusion = self.cfg['models']['fusion'],
            head_layer_sizes = head_cfg['layer_sizes'],
            head_out_dim = head_cfg['out_dim'],
            head_activation = head_cfg['activation'],
            head_dropout = head_cfg['dropout'],
            head_weight_init = head_cfg['weight_init'])

        self._log_model_params_info(model)

        return model
        
    def _log_model_params_info(self, model):
        # All params (trainable vs frozen)
        params_info = get_params_summary(model)
        # Log high-level stats
        self.logger.info(
            f"Total params: {params_info['total_params']:,} | "
            f"Trainable: {params_info['total_trainable_params']:,}"
        )
        # Optionally log per-layer trainability (or only in debug mode)
        for layer in params_info["layers"]:
            self.logger.debug(
                f"{layer['name']}: shape={layer['shape']}, "
                f"num={layer['num_params']}, trainable={layer['trainable']}"
            )
        # Also save to JSON so you have a permanent record
        params_outpath = self.exp_dir / "configs" / "params_info.json"
        with open(params_outpath, "w") as f:
            json.dump(params_info, f, indent=2)


    def load_split_data(self, df_path, source_cohorts=[], val_cohorts=[], val_ratio=0.15, target_cohort=None):
        """
        Split data into source, validation, and target cohorts, either by cohort or by stratified source split.
        Args:
        - df: full dataframe with ALL cohorts"""

        full_df = pd.read_csv(df_path, index_col=0)
        if self.task == "survival":
            missing = [c for c in ["time", "event"] if c not in full_df.columns]
            if missing:
                raise ValueError(f"Survival columns missing from index CSV: {missing}")

        elif self.task == "classification":
            label_col = "pathway_label"
            if label_col not in full_df.columns:
                raise ValueError(f"Label column '{label_col}' not found in index CSV. Available columns: {full_df.columns.tolist()}")
            if full_df[label_col].isna().any():
                n_missing = full_df[label_col].isna().sum()
                self.logger.warning(f"{n_missing} rows have NaN in '{label_col}' — dropping them.")
                full_df = full_df.dropna(subset=[label_col])
            unique = sorted(full_df[label_col].unique().tolist())
            self.logger.info(f"Classification label '{label_col}' | "
                            f"classes: {unique} | "
                            f"distribution: { {v: int((full_df[label_col]==v).sum()) for v in unique} }")

        else:
            raise ValueError(f"Unknown task='{self.task}'. Use 'survival' or 'classification'.")
        
        assert not set(val_cohorts) & set(source_cohorts), "val_cohorts and source_cohorts must be disjoint"

        full_source_df = full_df[full_df['project_id'].isin(source_cohorts)].copy()

        if val_cohorts:
            source_df = full_source_df
            # Carve out val cohorts from full df
            val_df = full_df[full_df['project_id'].isin(val_cohorts)].copy()
            self.logger.info(f"Validation: using cohort(s) {val_cohorts} | {val_df['patient_id'].nunique()} patients")
        else:
            source_ids, val_ids = self._source_val_split(full_source_df, val_ratio=val_ratio)
            source_df = full_df[full_df['patient_id'].isin(source_ids or set())].copy() 
            val_df = full_df[full_df['patient_id'].isin(val_ids or set())].copy() 
            
            self.logger.info(f"Validation: stratified source split (ratio={val_ratio}) | "
                            f"{val_df['patient_id'].nunique() if val_df is not None else 0} patients")
        
        target_df = full_df[full_df['project_id'] == target_cohort].copy()
        

        self.logger.info(
            f"Training df cohorts: {sorted(source_df['project_id'].unique().tolist())} | "
            f"{source_df['patient_id'].nunique()} patients"
        )
        self.logger.info(
            f"Val df cohorts: {sorted(val_df['project_id'].unique().tolist())} | "
            f"{val_df['patient_id'].nunique() if val_df is not None else 0} patients"
        )
        self.logger.info(
            f"Target df cohorts: {sorted(target_df['project_id'].unique().tolist())} | "
            f"{target_df['patient_id'].nunique() if target_df is not None else 0} patients"
        )
        return source_df, val_df, target_df
    
    
    def _check_wsi_files(self, *dfs):
        """
        Fail fast (seconds, not hours into a run) if WSI embedding files used by this experiment are
        missing on this node: the embeddings live on a node-local disk copied per node.
        data.wsi.drop_missing: true drops those slides instead (patients left without slides disappear);
        results are then not comparable with runs on nodes holding the complete copy.
        """
        wsi_cfg = self.cfg["data"]["wsi"]
        used = pd.concat([d["slide_id"] for d in dfs if d is not None])
        missing = find_missing_wsi(used, wsi_cfg["master_paths_df"])
        if missing.empty:
            self.logger.info(f"WSI files: all {used.nunique()} embedding files present on {socket.gethostname()}.")
            return dfs

        out = self.exp_dir / "logs" / f"missing_wsi_{socket.gethostname()}.csv"
        missing.to_csv(out, index=False)
        msg = (f"{len(missing)}/{used.nunique()} WSI embedding files missing on node {socket.gethostname()} "
               f"(e.g. {missing['slide_id'].head(3).tolist()}); full list: {out}.")
        if not wsi_cfg.get("drop_missing", False):
            raise FileNotFoundError(msg + " Re-copy the embeddings to this node (scripts/04a_copy_wsirna_md0*.sh), "
                                          "run on a node with the complete copy, or set data.wsi.drop_missing: true.")
        self.logger.warning(msg + " data.wsi.drop_missing=true -> dropping these slides.")
        drop = set(missing["slide_id"])
        return tuple(None if d is None else d[~d["slide_id"].isin(drop)].copy() for d in dfs)

    def _get_data_input_dims(self, df):
        """Get input dimensions for each modality from dataset."""
        dset = self._build_dataset(df)
        return dset.get_input_dims() # rna: 14315, wsi:768


    def _source_val_split(self, source_df, val_ratio: float = 0.15):
        """
        Hold out a stratified slice of source patients as a shared validation set.
        Used for early stopping in pre-training, fine-tuning, and direct learning.
        Args:
        - df: full dataframe with ALL cohorts (source + target + others)
        - val_ratio: proportion of source patients to hold out for validation (default: 0)
        Returns:
            val_df: DataFrame of held-out source patients (or None if no source cohorts)
        """
        from sklearn.model_selection import train_test_split

        self.logger.info("-."*60)
        self.logger.info(f"Setting aside validation set (ratio: {val_ratio}) from source cohorts")
        self.logger.info("-."*60)

        df = source_df.copy()    
        strat_col = "event" if self.task == "survival" else self.cfg["data"].get("classification", {}).get("label_col", "pathway_label")

        patients = (df[['patient_id', strat_col]]
                    .drop_duplicates(subset=['patient_id'])
                    .reset_index(drop=True))
        
        if len(patients) == 0:
            raise ValueError("Source cohorts found in config but no matching patients in data.")
        
        train_pats, val_pats = train_test_split(patients['patient_id'].values,
                                                test_size=val_ratio,
                                                stratify=patients[strat_col].values,
                                                random_state=self.base_seed)
        

        self.logger.info(f"Source val split: {len(val_pats)} patients held out | "
                        f"{len(train_pats)} remain for training")
        
        return set(train_pats), set(val_pats)
    

    # Clean up init_learner — all cohort logic now reads from clear self.* attributes:
    def init_learner(self, model=None):
        from camel.training.metatrainer import ReptileTrainer

        model = model or self.build_model()

        learner = ReptileTrainer(
            cfg=self.cfg,
            index_df=pd.concat([self.source_df, self.target_df]),            # source_train + target only (no val)
            source_df=self.source_df,
            val_df=self.val_df,
            target_df=self.target_df,
            test_cohort=self.test_cohort,
            model=model,
            modality=self.modality,
            mode=self.mode,
            cohort_sampling_mode=self.cfg['cohorts'].get("cohort_sampling_mode", "random"),
            output_dir=self.exp_dir,
            logger=self.logger,
            device=self.device,
            rng=self.global_rng,
            wandb_run=self.wandb_run,
        )
        learner.adapt_method_source = self.adapt_method_source   # read by run_test / run_direct_learning logs

        return learner


    def _get_ckpt(self, dir):
        'Get path of last checkpoint from a specified directory'
        import re
        ckpts_list = sorted(
            Path(dir).glob("*.pt"),
            key=lambda x: int(re.search(r'\d+', x.stem.split("_")[-1]).group())
        )
        
        if not ckpts_list:
            raise FileNotFoundError(f"No .pt checkpoints found in {dir}")
        last_ckpt = ckpts_list[-1]
        
        self.logger.info(f'Loading checkpoint of pre-trained model from {last_ckpt}')
        return last_ckpt


    def run(self, model, learner, learning_method=None, mode=None, checkpoint_dir=None):

        """Execute experiment based on mode and learning method. Needs a model and learner, which can be built/initialized here or passed in."""

        # model = model or self.build_model()
        # learner = learner or self.init_learner(model)
        if model is None:
            raise ValueError("Model must be provided to run the experiment.")
        if learner is None:
            raise ValueError("Learner must be provided to run the experiment.")
        if model is None and learner is None:
            raise ValueError("Must provide at least a model or a learner to run the experiment.")

        learning_method = learning_method or self.learning_method
        mode = mode or self.mode
        checkpoint_dir = checkpoint_dir or self.checkpoint_dir


        TRAIN_RUN_FUNCS = {
            'meta': learner.run_meta_learning,
            'direct': learner.run_direct_learning,
            'pretrain': learner.run_pretrain_finetune,
            'pretrain_meta': learner.run_pretrain_metalearn
        }

        self.logger.info(f"Running learning with method '{self.learning_method}' in '{self.mode}' mode...")
        if mode in ('test', 'train_test'):
            self.logger.info(f"Target adaptation method: {self.adapt_method}  [source: {self.adapt_method_source}]")

        ckpt=None
        if checkpoint_dir:
            ckpt = self._get_ckpt(checkpoint_dir)
        
        if learning_method == 'direct':
            model, results = learner.run_direct_learning(model=model, mode=mode) # direct learning  used target_df for training and testing on each episode 
            best_val_metric = None
        elif learning_method == 'meta':
            model, results, best_val_metric = learner.run_meta_learning(model, mode=mode, checkpoint=ckpt)
        elif learning_method == 'pretrain':
            model, results, best_val_metric = learner.run_pretrain_finetune(model, mode=mode, checkpoint=ckpt)
        elif learning_method == 'pretrain_meta':
            # Load checkpoint of pre-trained model or pre-train a model initialized from scratch
            # pretrain_ckpt=None
            # if self.checkpoint_dir:
            #     pretrain_ckpt = self._get_ckpt(self.checkpoint_dir)
            
            model, results, best_val_metric = learner.run_pretrain_metalearn(model, mode=mode, pretrain_checkpoint = ckpt)
            
        self.logger.info("Experiment completed successfully!")

        return model, results, best_val_metric
