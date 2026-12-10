# metatrainer.py
import pandas as pd
import numpy as np
import time
from typing import Optional, Union, Any, Dict, List, Tuple
from collections import OrderedDict
import copy
from tqdm import tqdm
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchsurv.metrics.cindex import ConcordanceIndex
from torchsurv.metrics.brier_score import BrierScore
from torchsurv.loss.cox import baseline_survival_function, survival_function_cox
from torchsurv.stats.ipcw import get_ipcw
from sklearn.model_selection import train_test_split

# Local
from camel.utils.helpers import results_to_dataframe, extract_cindex_res
from camel.utils.train_utils import get_optimizer

from camel.training.losses import survcon_loss, cox_loss
from camel.training.adaptation import (ADAPT_METHODS, EARLY_STOPPING_MODES, AdaptStage,
                                       build_stages, set_trainable, train_mode, trainable_names)
from camel.mymodels.lora import inject_lora, merge_lora
from camel.training.paired_bootstrap import paired_bootstrap_adaptation, summary_keys, save_replicates, replicates_filename
from camel.training.paired_bootstrap import ibs as ibs_score
# Dataset
from camel.dataset.adapters import RNAAdapter, WSIAdapter
from camel.dataset.MMSlideDset import MMSlideDset



class ReptileTrainer:
    # Metrics to use for early stopping and model selection, by task type
    TASK_DEFAULT_METRICS = {
    "survival": "val_cindex",
    "classification": "val_auroc",
    }
    
    def __init__(self, 
                 cfg: Dict[str, Any], 
                 index_df: pd.DataFrame,                 # df with [source_train, target]
                 source_df: pd.DataFrame=None,           # df with [source_train] or training cohort
                 val_df: pd.DataFrame=None,              # df with [source_val] or validation cohort
                 target_df: pd.DataFrame=None,           # df with [target] or test cohort
                 test_cohort: str = None,  
                 model: nn.Module = None,                       
                 modality: str = None,
                 mode: str = "train_test",                  
                 patient_col: str = "patient_id",
                 event_col: str = "event",      
                 cohort_sampling_mode: str = "round_robin",
                 output_dir: str = '',                           
                 device: torch.device = None,
                 logger: object = None,
                 rng = None,
                 wandb_run: object = None,   # optional, for mid-training logging
                 ):
                 
        self.cfg = cfg
        # Dataframes
        self.index_df = index_df # source (train) + target (test)
        self.source_df = source_df
        self.val_df   = val_df
        self.target_df  = target_df
        
        self.task = cfg.get("task", "survival")

        self.modality = self._set_modality(cfg) if modality is None else modality
        # general params
        self.train_params = cfg['train']
        self.num_workers = int(self.train_params.get('num_workers', 0))
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.logger = logger
        # cohorts and columns of interest
        self.source_cohorts = cfg['cohorts']['source']
        self.target_cohort = cfg['cohorts']['target']
        self.patient_col = patient_col
        self.event_col = event_col
        # if no Generator is passed, create one from config seed
        base_seed = int(cfg.get('experiment', {}).get('seed', 42))
        self.rng = rng if rng is not None else np.random.default_rng(base_seed)
        # sampling mode
        self._set_sampling_mode(cohort_sampling_mode)
        self._last_task_cohort = None

        self.model = model
        self.mode = mode
        self.output_dir = output_dir
        self.test_cohort = test_cohort

        

        self.wandb_run = wandb_run
    
    @property
    def _strat_col(self) -> str:
        """Column to use for stratified splits — event for survival, label for classification."""
        if self.task == "survival":
            return self.event_col
        return "pathway_label"

    def _set_modality(self, cfg):
        modalities = cfg['modalities']
        if set(modalities) == {'rna', 'wsi'}:
            modality = 'multimodal'
        elif modalities == ['rna']:
            modality = 'rna'
        elif modalities == ['wsi']:
            modality = 'wsi'
        else:
            raise ValueError(f"Bad modalities: {modalities}")
        return modality

    def _set_sampling_mode(self, cohort_sampling_mode:str):
        """Set sampling mode. Valid: random & round_robin"""
        cohort_sampling_mode = cohort_sampling_mode.lower()
        if cohort_sampling_mode not in {"random", "round_robin"}:
            raise ValueError(f"Unsupported cohort_sampling_mode={cohort_sampling_mode}. "
                             "Use 'random' or 'round_robin'.")
        
        self.cohort_sampling_mode = cohort_sampling_mode
        self._rr_cohort_idx = 0  # round-robin pointer

    def _get_early_stop_metric(self, val_df=None) -> str:
        """
        Determine early stopping metric:
        - No val_df → train_loss (regardless of task)
        - val_df + survival → val_cindex
        - val_df + classification → val_auroc
        """
        if val_df is None or (hasattr(val_df, '__len__') and len(val_df) == 0):
            return "train_loss"
        task = self.cfg.get("task", "survival")
        if task not in self.TASK_DEFAULT_METRICS:
            if self.logger:
                self.logger.warning(f"Unknown task '{task}' — falling back to 'val_cindex'. Add '{task}' to TASK_DEFAULT_METRICS.")
            return "val_cindex"
        return self.TASK_DEFAULT_METRICS[task]
    
    @torch.no_grad()
    def _clone_params_only(self, model: torch.nn.Module) -> OrderedDict:
        """Clone parameters only (exclude buffers)"""
        return OrderedDict({k: p.detach().clone() for k, p in model.named_parameters()})


    def _param_name_set(self, model):
        return {name for name, _ in model.named_parameters()}
    
    # ----- Data sampling and splitting utilities -----

    def _sample_patients_from_pool(
        self,
        df: pd.DataFrame,
        n_patients: int,
        uncensored_ratio: float = None,
        patient_col: str = "patient_id",
        rng: np.random.Generator = None):
        """
        Sample n_patients from an already-filtered patient pool.
        If uncensored_ratio is None → random (i.e. natural cohort-specific censoring).
        Otherwise → stratified by event, with specified amount of censoring.
        rng: optional dedicated Generator (default: the trainer-wide self.rng).
        
        Returns list of patient IDs.  Raises ValueError if pool is too small.
        """
        gen = self.rng if rng is None else rng
        strat_col = self._strat_col   # "event" for survival, "pathway_label" for classification

        pats = (df[[patient_col, strat_col]].drop_duplicates(subset=[patient_col]).reset_index(drop=True))
        
        # --- Determine effective ratio ---
        if uncensored_ratio is None:
            # Natural cohort ratio for both tasks
            ids = pats[patient_col].values
            if len(ids) < n_patients:
                raise ValueError(f"Pool has {len(ids)} patients, need {n_patients}.")
            return gen.choice(ids, size=n_patients, replace=False).tolist()

        ratio = float(np.clip(uncensored_ratio, 0.0, 1.0))

        # --- Stratified sampling (shared logic for survival and classification) ---
        n_pos = min(max(1, int(round(n_patients * ratio))), n_patients) if ratio > 0 else 0
        n_neg = n_patients - n_pos
        pos = pats[pats[strat_col] == 1][patient_col].values
        neg = pats[pats[strat_col] == 0][patient_col].values

        if len(pos) < n_pos or len(neg) < n_neg:
            raise ValueError(f"Pool cannot meet stratification (task={self.task}, col={strat_col}): "
                f"need {n_pos}/{n_neg}, have {len(pos)}/{len(neg)}.")

        pos_sel = gen.choice(pos, size=n_pos, replace=False) if n_pos else np.array([], dtype=object)
        neg_sel = gen.choice(neg, size=n_neg, replace=False) if n_neg else np.array([], dtype=object)
        return gen.permutation(np.concatenate([pos_sel, neg_sel])).tolist()

    def sample_task(self, df: pd.DataFrame, mode:str = "by_cohort", **kwargs):
        if mode == "by_cohort":
            return self._sample_task_by_cohort(df, **kwargs)
        elif mode == "mixed":
            return self._sample_task_mixed(df, **kwargs)
        else:
            raise ValueError(f"Unknown task sampling mode: {mode}")

    def _sample_task_mixed(self, 
                           df: pd.DataFrame,
                           n_patients: int = 50,
                           uncensored_ratio: float = None,
                           **kwargs):  # absorb max_tries etc.):
        
        """Sample a task from the pooled patient population across all relevant cohorts."""
        cohorts = df.project_id.unique().tolist()

        df = df[df['project_id'].isin(cohorts)]
        res = self._sample_patients_from_pool(df, n_patients, uncensored_ratio)
        self._last_task_cohort = "mixed(" + ",".join(cohorts) + ")"
        return res

    def _sample_task_by_cohort(
        self,
        df: pd.DataFrame,
        n_patients: int = 50,
        uncensored_ratio: float = None,
        max_tries: int = 100,
    ) -> list:
        """
        Sample n_patients from exactly one cohort in df.
        Caller is responsible for pre-filtering df to the relevant cohorts
        (e.g. source-only for meta-training, target-only for adaptation).

        Cohort is selected either randomly or round-robin (self.cohort_sampling_mode).
        Falls back to the next cohort if the selected one can't satisfy the
        requested n_patients / uncensored_ratio — up to max_tries attempts.

        Returns list of patient IDs.
        """
        if n_patients <= 0:
            raise ValueError("n_patients must be > 0.")

        gen = self.rng
        all_cohorts = df['project_id'].unique().tolist()

        if not all_cohorts:
            raise ValueError("df is empty or has no 'project_id' column.")

        # --- Build ordered list of cohorts to try ---
        if self.cohort_sampling_mode == "random":
            selected_cohorts = list(gen.permutation(all_cohorts))

        elif self.cohort_sampling_mode == "round_robin":
            n_cohorts = len(all_cohorts)
            start = self._rr_cohort_idx
            selected_cohorts = [
                all_cohorts[(start + i) % n_cohorts]
                for i in range(min(max_tries, n_cohorts))
            ]
            self._rr_cohort_idx = (self._rr_cohort_idx + 1) % n_cohorts

        else:
            raise ValueError(f"Unsupported cohort_sampling_mode='{self.cohort_sampling_mode}'.")

        # --- Try up to max_tries cohorts ---
        last_error = None
        for cohort in selected_cohorts[:max_tries]:
            cohort_df = df.loc[df['project_id'] == cohort]
            try:
                result = self._sample_patients_from_pool(cohort_df, n_patients, uncensored_ratio)
                self._last_task_cohort = cohort
                return result
            except ValueError as e:
                last_error = str(e)

        raise ValueError(last_error or "No candidate cohorts were available to sample from.")


    def _stratified_support_query_split(
        self,
        sampled_ids: list,
        df: pd.DataFrame,
        k_support: int = 5,
        rng = 0):
        """
        Split sampled patient IDs into (support, query) with ~same uncensored ratio (event==1),
        using an exact support size (K-shot).

        Args:
        sampled_ids : list of patient IDs (already unique, from one task)
        df    : dataframe with at least [patient_col, event_col]
        k_support   : number of patients to include in support (K-shot)

        Returns:
        support_ids, query_ids : lists of patient IDs
        """

        patient_col = "patient_id"
        event_col = "event"
        # --- RNG ---
        gen = rng or self.rng

        # --- Map patient -> event label (ensure one row per patient) ---
        pats = (df[[patient_col, event_col]].drop_duplicates(subset=[patient_col]).set_index(patient_col))
        missing = [pid for pid in sampled_ids if pid not in pats.index]
        if missing:
            raise KeyError(f"{len(missing)} sampled IDs missing from df (e.g., {missing[:3]}).")

        sampled_ids = np.array(sampled_ids)
        labels = pats.loc[sampled_ids, event_col].astype(int).values
        
        pos_ids = sampled_ids[labels == 1]
        neg_ids = sampled_ids[labels == 0]

        # --- Compute how many positives in support (preserve ratio) ---
        total = len(sampled_ids)
        if k_support <= 0 or k_support >= total:
            raise ValueError(f"k_support must be in [1, {total-1}] to allow a non-empty query set.")

        ratio = len(pos_ids) / total if total > 0 else 0.0
        n_pos_sup = int(round(k_support * ratio))
        n_pos_sup = min(n_pos_sup, len(pos_ids))
        n_neg_sup = k_support - n_pos_sup
        n_neg_sup = min(n_neg_sup, len(neg_ids))

        # If rounding left unused slots, fill with whichever class has remaining
        while n_pos_sup + n_neg_sup < k_support:
            if len(pos_ids) - n_pos_sup >= len(neg_ids) - n_neg_sup and n_pos_sup < len(pos_ids):
                n_pos_sup += 1
            elif n_neg_sup < len(neg_ids):
                n_neg_sup += 1
            else:
                break

        # --- Sample support ---
        sup_pos = gen.choice(pos_ids, size=n_pos_sup, replace=False) if n_pos_sup > 0 else np.array([], dtype=object)
        sup_neg = gen.choice(neg_ids, size=n_neg_sup, replace=False) if n_neg_sup > 0 else np.array([], dtype=object)
        support = np.concatenate([sup_pos, sup_neg])
        # --- Query = remaining ---
        support_set = set(support)
        query = np.array([pid for pid in sampled_ids if pid not in support_set])
        # --- Shuffle to avoid class ordering bias ---
        support = gen.permutation(support).tolist()
        query = gen.permutation(query).tolist()

        return support, query

    def _support_query_split(
            self,
            df: pd.DataFrame,
            task_samples_ids: list,
            k_support: int,
            max_tries: int = 100):
            """
            Repeatedly call stratified_support_query_split until
            the QUERY set has at least one event, or max_tries is reached.
            Returns (support_ids, query_ids). Raises RuntimeError if it fails.
            """
            for i in range(max_tries):
                support_ids, query_ids = self._stratified_support_query_split(task_samples_ids, df, k_support, self.rng)
                query_df = df[df[self.patient_col].isin(query_ids)]
                n_events_query = int(query_df[self.event_col].sum())

                if n_events_query > 0:
                    return support_ids, query_ids

            # If we get here, all attempts failed
            raise RuntimeError(f"Failed to obtain a query set with at least one event "
                               f"after {max_tries} attempts (task size={len(task_samples_ids)}, k_support={k_support}).")


    def _make_loader(self, ds, shuffle: bool, batch_size: int = 1) -> DataLoader:
        """DataLoader with a worker policy that avoids spawning processes for nothing.

        - RNA-only: features are an in-memory tensor lookup (microseconds) -> num_workers=0.
        - Small datasets (few-shot episodes, < 64 items): worker start-up costs more than
          loading a handful of slide files -> num_workers=0.
        - Otherwise (large WSI / multimodal sets): use the configured workers.
        Fewer worker launches also removes the /dev/shm pressure behind the
        'unable to open shared memory object' crash.
        """
        if self.modality == 'rna' or len(ds) < 64:
            n_workers = 0
        else:
            n_workers = self.num_workers
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=False,
                          num_workers=n_workers, pin_memory=False,
                          persistent_workers=False)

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
    
    # ---- Training /Meta-training methods -----
    def _get_optimizer_from_config(self, model: nn.Module, config_key: str) -> torch.optim.Optimizer:
        """
        Helper to get optimizer from config.
        
        Args:
            model: Model to optimize
            config_key: Key path in config (e.g., 'train.optimizer.outer' or 'train.optimizer.inner')
        """
        keys = config_key.split('.')
        opt_cfg = self.cfg
        for key in keys:
            opt_cfg = opt_cfg[key]
        
        return get_optimizer(model, opt_cfg, self.logger)
    

    def _get_scheduler(self, optimizer, scheduler_name: str, n_epochs: int):
        """Create LR scheduler from config name."""
        if scheduler_name is None or scheduler_name == "null":
            return None
        elif scheduler_name == "cosine":
            # steps every epoch — decays lr from initial → 0 over n_epochs
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=n_epochs, eta_min=1e-6
            )
        else:
            raise ValueError(f"Unknown scheduler '{scheduler_name}'. "
                            "Valid options: null, reduce_on_plateau, cosine, cosine_warmup")


    def _compute_loss(self, task, y_true, y_pred, z_rna, z_wsi):
        """
        Decide between:
        - Cox-only (unimodal OR lambda_cos == 0)
        - Cox + contrastive (multimodal and lambda_cos > 0)
        using the losses from training.losses.
        """

        if task == "classification":
            from camel.training.losses import classification_loss
            # y_true[:, 0] holds the binary label (0/1); no time dimension needed
            labels = y_true[:, 0]
            loss = classification_loss(labels, y_pred)
            loss_dict = {"bce": loss.detach(), "cosine": torch.tensor(0.0, device=self.device)}
            return loss, loss_dict
        
        loss_cfg = self.cfg["train"]["loss"]
        lambda_cos = float(loss_cfg["lambda_cos"])
        margin = float(loss_cfg["margin"])
        eps = float(1e-8)

        # ensure shapes
        # y_true: [N,2] -> (time, event)
        y_time = y_true[:, 0]
        y_event = y_true[:, 1]
        y_pred_flat = y_pred.view(-1) if (y_pred.ndim == 2 and y_pred.size(1) == 1) else y_pred

        # ---------- UNIMODAL: always Cox-only ----------
        if self.modality in ["rna", "wsi"]:
            if lambda_cos != 0.0 and self.logger is not None:
                self.logger.warning(f"lambda_cos={lambda_cos} but modality='{self.modality}' is unimodal; ignoring contrastive term and using Cox only.")

            cox = cox_loss(y_time, y_event, y_pred_flat, eps=eps)
            loss_dict = {"cox": cox.detach(), "cosine": torch.tensor(0.0, device=self.device)}
            return cox, loss_dict

        # ---------- MULTIMODAL ----------
        # safety: need both modalities if we ever want contrastive term
        if z_rna is None or z_wsi is None:
            raise ValueError("Multimodal training requires both z_rna and z_wsi.")

        # If lambda_cos == 0.0 → Cox-only even in multimodal
        if lambda_cos == 0.0:
            cox = cox_loss(y_time, y_event, y_pred_flat, eps=eps)
            loss_dict = {"cox": cox.detach(), "cosine": torch.tensor(0.0, device=self.device)}
            return cox, loss_dict

        # Full contrastive + Cox
        total, loss_dict = survcon_loss(z_rna,z_wsi,y_true,y_pred_flat,margin,lambda_cos,eps,self.device)   # important: pass your actual device
        
        return total, loss_dict

    @torch.no_grad()
    def _compute_avg_param_delta(self, theta_params: OrderedDict, phi_params_list: List[OrderedDict]):
        """Compute avg(ϕᵗ − θ),i.e. average over task specific updates, over parameters only."""
        avg = OrderedDict({k: torch.zeros_like(v) for k, v in theta_params.items()})
        n = len(phi_params_list)
        for phi in phi_params_list:
            for k in avg.keys():
                avg[k].add_(phi[k] - theta_params[k])
        for k in avg.keys():
            avg[k].div_(n)
        return avg
    
    def _outer_step_with_optimizer(self, 
                                model: torch.nn.Module,
                                avg_delta_by_name, 
                                optimizer):
        # Optimizer update rule = θ ← θ - lr * delta
        # After all tasks, outer update as: θ ← θ + ε * avg_delta, with avg_delta = 1/n Σ(ϕᵗ − θ)
        # To update reptile-style but using optimizer:
        # 1. the delta is negated
        # 2. lr = eps
        # optimizer should be created on model.parameters() with lr=outer_lr
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            for name, p in model.named_parameters():
                # Reptile: θ ← θ + ε * avg_delta
                # Optimizer: θ ← θ - lr * grad  => set grad = -avg_delta
                g = -avg_delta_by_name[name]    # ensure only param keys present
                # ensure device/dtype match
                if g.device!= p.device: g = g.to(p.device)
                if g.dtype != p.dtype:  g = g.to(p.dtype)
                p.grad = g.clone().requires_grad_(False)
        optimizer.step()

    def inner_task_train(self,
                         model: torch.nn.Module,
                         train_df: pd.DataFrame,
                         optimizer_config_path: str = 'train.meta.optimizer.inner', 
                         k_steps:int=5,
                         batch_size=None, 
                         return_loss=False):
        """do_base_learning in MMOSurv.
        Inner-loop learning on task T drawn from the training samples of relevant source cancers, 
        given initialization parameters θ.
        1. copy the initialization parameters θ to task-specific parameters ϕ
        2. do k inner steps of optimization to update ϕ 
        When 
        """
        # 1. Clone model for task-specific parameters (ϕ)
        task_model = copy.deepcopy(model).to(self.device)
        train_mode(task_model)      # == .train(), but fully frozen branches stay in eval mode

        # New inner optimizer per task (common in Reptile)
        #opt = torch.optim.SGD(task_model.parameters(), lr=lr)
        # opt = torch.optim.SGD((p for p in task_model.parameters() if p.requires_grad), lr=lr)   # guarantees consistency between what you log as “trainable” and what actually gets updated
        # opt = torch.optim.Adam((p for p in task_model.parameters() if p.requires_grad), lr=float(lr))
        optimizer = self._get_optimizer_from_config(task_model, optimizer_config_path)

        ds = self._build_dataset(train_df)
        
        if len(ds) == 0:
            raise ValueError("Empty task dataset passed to inner_task_train")
        
        # With MIL, use batch size = 1. Then accumulate batch_size_inn predictions to compute loss and c-index
        # When batch_size_inn = None -> batch_size_accum = len(ds) -> 1 step = 1 epoch = 1 full pass over data
        batch_size_accum = batch_size if batch_size is not None else len(ds)
        
        dl = self._make_loader(ds, shuffle=True)
        
        accum_dict = {'preds':[], 'true':[], 'z_rna':[], 'z_wsi':[]}
        # Per-step histories
        loss_history = []
        loss_dict_history = []  # list of dicts
        
        # 4. Perform exactly k_steps of adaptation
        try:
            step_count = 0
            while step_count < k_steps:
                for batch_n, (x, y, metadata) in enumerate(dl):
                    if step_count >= k_steps:
                        break
                    # ----------- training logic -----------                    
                    x_rna = x.get('rna')
                    x_wsi = x.get('wsi')

                    if x_rna is not None:
                        x_rna = x_rna.to(self.device)
                    if x_wsi is not None:
                        x_wsi = x_wsi.to(self.device)
                    y = y.to(self.device)

                    y_pred, embeds = task_model(x_rna, x_wsi, return_embeds=True)

                    accum_dict['preds'].append(y_pred)
                    accum_dict['true'].append(y)
                    if 'rna' in embeds:
                        accum_dict['z_rna'].append(embeds['rna'])
                    if 'wsi' in embeds:
                        accum_dict['z_wsi'].append(embeds['wsi'])

                    flush = ((batch_n + 1) % batch_size_accum == 0) or ((batch_n + 1) == len(dl))

                    if not flush:
                        continue

                    y_preds_accum = torch.cat(accum_dict['preds'], dim=0).to(self.device)          # [batch_size, 1] 
                    y_true_accum = torch.cat(accum_dict['true'], dim=0).to(self.device)            # [batch_size, 2] (time, event)
                    
                    # may be empty in unimodal runs
                    z_rna_accum = (torch.cat(accum_dict['z_rna'], dim=0).to(self.device) if len(accum_dict['z_rna']) > 0 else None)
                    z_wsi_accum = (torch.cat(accum_dict['z_wsi'], dim=0).to(self.device) if len(accum_dict['z_wsi']) > 0 else None)
                    if self.task == "survival":
                        n_events_batch = (y_true_accum[:, 1] == 1).sum().item()
                        if n_events_batch == 0:
                            accum_dict = {'preds': [], 'true': [], 'z_rna': [], 'z_wsi': []}
                            continue
                    
                    # ---- unified loss (Cox-only or Cox+contrastive) ----
                    loss, loss_dict = self._compute_loss(self.task, y_true_accum, y_preds_accum, z_rna_accum, z_wsi_accum)

                    # Backward and step
                    optimizer.zero_grad() 
                    loss.backward()
                    optimizer.step()
                    step_count += 1

                    # Record history (detach to plain floats)
                    loss_history.append(float(loss.detach().item()))
                    loss_dict_history.append({k: float(v.detach().item()) for k, v in loss_dict.items()})

                    self.logger.info(f"  [inner] step {step_count}/{k_steps} "
                                    f"loss={loss_history[-1]:.4f} "
                                    + " ".join([f"{k}={loss_dict_history[-1][k]:.4f}" for k in loss_dict_history[-1]])
                                    )

                    # >>> IMPORTANT: reset for the next inner step <<<
                    del loss, y_preds_accum, y_true_accum, z_rna_accum, z_wsi_accum
                    accum_dict = {'preds': [], 'true': [], 'z_rna': [], 'z_wsi': []}
        finally:
            torch.cuda.empty_cache()
        
        if return_loss:
            return task_model, loss_history, loss_dict_history
        return task_model

    def meta_train(self,
                    model:nn.Module,
                    # index_df:pd.DataFrame,
                    train_df:pd.DataFrame, 
                    val_df:pd.DataFrame,
                    # outer loop params
                    n_iterations_out:int = 20,                  # number of outer meta-training iterations (parameter update steps)
                    n_tasks_out:int = 5,                        # number of tasks, per outer iteration, sampled and used for inner adaptation
                    # eps:float = 0.1,                          # outer-loop step size (i.e. outer learning rate if updating θ with optimizer)                             
                    # inner loop params
                    k_steps_inn:int = 5,                        # number of inner-loop optimization steps per task
                    batch_size_inn:int = None,                  # batch size for inner-loop optimization. If None, use all samples (batch_size_out) in task
                    # lr_inn:int = 0.01,                        # inner-loop learning rate
                    # task sampling params
                    batch_size_out:int = 50,                    # dimension of each outer task (number of patients per task)
                    uncensored_ratio:float = 0.25,              # ratio of uncensored patients in each task batch
                    max_tries: int = 100,
                    # early stopping params
                    ES_patience: int = 20,
                    min_delta: float = 1e-4,  
                    validate_every: int = 1,
                    save_checkpoint_every: int = None, 
                    output_dir: Path = Path('.')):                      # experiment output dir (ex. exp/MM_Cox_leaveout_BRCA/train_test/meta/...)
        """
        Outer-loop learning: updates for n_iterations times the initialization parameters θ, across tasks drawn 
        from the training samples of related source cancers.
        Args:
        - index_df: dataframe with all samples to draw tasks from (should be filtered to source cohorts, but can also contain test cohort if you want to sample from it)
        - val_df: dataframe for validation 

        Returns:
        - meta-initialized model (θ after training)
        """
        
        model = copy.deepcopy(model).to(self.device)
        # Optimizer outside loop: keep momentum memory
        optimizer = self._get_optimizer_from_config(model, "train.meta.optimizer.outer")

        best_val_metric = -np.inf
        best_iter = -1
        best_state = None
        patience_counter = 0

        task_sampling_mode = self.cfg['train']['meta'].get('task_sampling_mode', 'by_cohort')

        early_stopping_metric = self._get_early_stop_metric(val_df)
        
        for it in tqdm(range(n_iterations_out)):        # like epochs for direct learning??
            t0 = time.time()
            # Snapshot θ and collect parameter keys
            theta_params = self._clone_params_only(model) # not buffers, only params
            
            phi_params_list = []
            self.logger.info(f"\n ==== Outer Iteration {it+1}/{n_iterations_out}")
            # Initialize accumulator (zeros, same shape as params)
            avg_delta_by_name = OrderedDict({k: torch.zeros_like(v) for k, v in theta_params.items()})
            
            # Sample task from source cohorts, stratified by censoring status, learn on it, store model parameters
            for task_idx in range(n_tasks_out):  # Meta-batch of tasks
                # --- Task Sampling ---
                task_samples_ids = self.sample_task(df = train_df,
                                                    mode = task_sampling_mode,
                                                    n_patients = batch_size_out,
                                                    uncensored_ratio = uncensored_ratio,
                                                    max_tries = max_tries)
                task_df = train_df[train_df[self.patient_col].isin(task_samples_ids)].copy() # get all slides for those patients
    
                if self.task == "survival":
                    unc = task_df[self.event_col].sum()
                    self.logger.info(f"Task {task_idx+1}/{n_tasks_out} ({self._last_task_cohort}): "
                                    f"{len(task_samples_ids)} patients → {len(task_df)} slides | "
                                    f"{unc} uncensored ({unc/len(task_df):.2%})")
                else:
                    self.logger.info(f"Task {task_idx+1}/{n_tasks_out} ({self._last_task_cohort}): "
                                    f"{len(task_samples_ids)} patients → {len(task_df)} slides")
                
                # ------------- inner loop for adaptation from θ → ϕ^t --------------------
                # inner-loop learning on source task (Do K inner steps per task starting from θ)
                task_model, task_loss_hist, task_losses_hist_dict = self.inner_task_train(model = model,
                                                                                          #index_df = task_df,
                                                                                          train_df = task_df,
                                                                                          optimizer_config_path = 'train.meta.optimizer.inner',
                                                                                          k_steps = k_steps_inn,
                                                                                          batch_size = batch_size_inn,
                                                                                          return_loss=True)
                
                 # ---- Accumulate delta in-place, then immediately free task_model ----
                with torch.no_grad():
                    for k,p in task_model.named_parameters():
                        avg_delta_by_name[k].add_(p - theta_params[k])  # accumulate delta = (ϕᵗ − θ) for this task
                
                del task_model          # explicit free
                torch.cuda.empty_cache()

                if len(task_loss_hist):
                    # to work with both classification and survival
                    keys_str = " ".join([f"{k}={task_losses_hist_dict[0][k]:.4f}" for k in task_losses_hist_dict[0]])
                    self.logger.info(f"  Inner task loss: start={task_loss_hist[0]:.4f} ({keys_str})"
                                    f"  → end={task_loss_hist[-1]:.4f} | Δ={task_loss_hist[0]-task_loss_hist[-1]:.4f}")
            
            # --- Outer Update ---
            # Divide accumulator Σ(ϕᵗ − θ) by n_tasks to get the mean for outer update
            with torch.no_grad():
                for k in avg_delta_by_name:
                    avg_delta_by_name[k].div_(n_tasks_out)

            assert self._param_name_set(model) == set(avg_delta_by_name.keys())
            # Outer step via optimizer using synthetic grads
            self._outer_step_with_optimizer(model, avg_delta_by_name, optimizer)

            # To detect exploding/vanishing gradients
            with torch.no_grad():
                total_update_norm = sum((v**2).sum().item() for v in avg_delta_by_name.values())**0.5
            self.logger.info(f"Outer update L2 norm: {total_update_norm:.6f}")
            self.logger.info(f"Iteration time: {time.time() - t0:.2f}s")

            # --- Validation-based early stopping ---
            

            if val_df is not None and ES_patience is not None:
                if (it + 1) % validate_every == 0 or (it + 1) == n_iterations_out:
                    _, _, val_metric = self.eval_model(model, val_df)   
                    self.logger.info(f"  [meta val] {early_stopping_metric}: {val_metric:.4f}")

                    if val_metric > best_val_metric + min_delta:
                        best_val_metric = val_metric
                        best_iter = it + 1
                        best_state = copy.deepcopy(model.state_dict())
                        patience_counter = 0
                        self.logger.info(f"  ✓ {early_stopping_metric} improved to {best_val_metric:.4f}")
                    else:
                        patience_counter += 1
                        self.logger.info(f"  ✗ No improvement (patience: {patience_counter}/{ES_patience})")
                        if patience_counter >= ES_patience:
                            self.logger.info(f"Early stopping at outer iteration {it+1}")
                            break
                    
                    # Wandb
                    if self.wandb_run is not None:
                        self.wandb_run.log({
                            f"best_{early_stopping_metric}": best_val_metric,
                            "best_iter": best_iter,
                            "outer_iteration":  it + 1,
                            "patience":         patience_counter,
                            "outer_update_norm": total_update_norm,
                        })
            

            if save_checkpoint_every is not None and save_checkpoint_every >= 0:
                checkpoint_dir = output_dir / "checkpoints"
                checkpoint_dir.mkdir(parents=True, exist_ok=True)

                def _save_meta_ckpt(tag: str):
                    ckp_path = checkpoint_dir / f"mt_model_{tag}.pt"
                    torch.save({'model_state_dict': model.state_dict(),
                                'config': self.cfg,
                                'timestamp': datetime.now().isoformat()}, ckp_path)
                    self.logger.info(f"Meta-trained model saved to: {ckp_path}")

                es_active = val_df is not None and ES_patience is not None

                if save_checkpoint_every == 0:
                    # save on improvement (ES) or at final iteration (no ES)
                    if es_active and patience_counter == 0:      # patience reset → improvement just happened
                        _save_meta_ckpt(f"best_it{it+1}")
                    elif not es_active and (it + 1) == n_iterations_out:
                        _save_meta_ckpt("last")
                else:
                    # save every N iterations
                    if (it + 1) % save_checkpoint_every == 0 or (it + 1) == n_iterations_out:
                        _save_meta_ckpt(f"it{it+1}")

        # (after loop) restore best
        if best_state is not None:
            model.load_state_dict(best_state)
            self.logger.info(f"Restored best meta-model ({early_stopping_metric}: {best_val_metric:.4f})")
            
            del best_state  # free immediately after restore
            torch.cuda.empty_cache()
        
        self.logger.info("Meta-training completed ✅")
            
        return model, best_val_metric

    def _train_supervised(self,
                      model: nn.Module,
                      train_df: pd.DataFrame,
                      val_df: pd.DataFrame = None,
                      optimizer: torch.optim.Optimizer = None,
                      scheduler: torch.optim.lr_scheduler._LRScheduler = None,
                      n_epochs: int = 50,
                      batch_size: int = 1,
                      batch_size_accum: int = 16,
                      ES_patience: int = 10,
                      min_delta: float = 1e-4,  
                      validate_every: int = 1,
                      save_every: int = None
                      ):
        """
        Standard supervised training loop with flexible early stopping.
        
        Args:
            early_stopping_metric: 'val_cindex' (default, needs val_df) or 'train_loss' (no val_df needed) 
            min_delta: Minimum improvement to count (for train_loss mode)
        
        Behavior:
            - If val_df provided AND early_stopping_metric='val_cindex': 
                Original behavior (stop when val C-index stops improving)
            - If val_df is None OR early_stopping_metric='train_loss':
                Stop when train loss plateaus (for small datasets like 20 patients)
        """
        model = model.to(self.device)
        ds = self._build_dataset(train_df)
        dl = self._make_loader(ds, shuffle=True, batch_size=batch_size)
        
        batch_size_accum = batch_size_accum or len(ds)
        self.logger.info(f"Dataset size: {len(ds)} | batch_size_accum: {batch_size_accum} → "
                 f"{'SAME (dataset smaller)' if len(ds) <= batch_size_accum else 'effective batching'}")
        
        history = {'train_loss': [], 'val_loss': [], 'val_metric': []}
        # Validation
        # - val_df
        #   - task:survival --> val_cindex 
        #   - task:classification --> val_acc/val_auroc
        # - No val_df → train_loss-based early stopping

        early_stopping_metric = self._get_early_stop_metric(val_df)
        use_val_based_stopping = early_stopping_metric != "train_loss"
        
        if use_val_based_stopping:
            self.logger.info(f"Early stopping: validation {early_stopping_metric} (patience={ES_patience})")
            best_metric = -np.inf  # Higher is better for C-index and ACC/AUROC
            compare_fn = lambda new, best: new > best + min_delta
        else:
            self.logger.info(f"Early stopping: train loss plateau (patience={ES_patience}, min_delta={min_delta})")
            best_metric = float('inf')  # Lower is better for loss
            compare_fn = lambda new, best: new < best - min_delta
        
        best_state = None
        patience_counter = 0
        
        for epoch in range(n_epochs):
            train_mode(model)       # == .train(), but fully frozen branches stay in eval mode
            self.logger.info(f"=== Epoch {epoch+1}/{n_epochs} ===")

            epoch_losses = []
            accum_dict = {'preds': [], 'true': [], 'z_rna': [], 'z_wsi': []}

            for batch_n, (x, y, _meta) in enumerate(dl):            
                
                x_rna = x.get('rna')
                x_wsi = x.get('wsi')
                
                if x_rna is not None:
                    x_rna = x_rna.to(self.device)
                if x_wsi is not None:
                    x_wsi = x_wsi.to(self.device)
                y = y.to(self.device)
                
                y_pred, embeds = model(x_rna, x_wsi, return_embeds=True)
                
                accum_dict['preds'].append(y_pred)
                accum_dict['true'].append(y)
                if 'rna' in embeds:
                    accum_dict['z_rna'].append(embeds['rna'])
                if 'wsi' in embeds:
                    accum_dict['z_wsi'].append(embeds['wsi'])
                
                flush = ((batch_n + 1) % batch_size_accum == 0) or ((batch_n + 1) == len(dl))
                
                if not flush:
                    continue
                
                y_preds_accum = torch.cat(accum_dict['preds'], dim=0).to(self.device)   
                y_true_accum = torch.cat(accum_dict['true'], dim=0).to(self.device) 
                
                z_rna_accum = (torch.cat(accum_dict['z_rna'], dim=0).to(self.device) if accum_dict['z_rna'] else None)
                z_wsi_accum = (torch.cat(accum_dict['z_wsi'], dim=0).to(self.device) if accum_dict['z_wsi'] else None)
                
                # Skip if no events
                n_events_batch = (y_true_accum[:, 1] == 1).sum().item()
                if self.task == "survival": 
                    if n_events_batch == 0:
                        accum_dict = {'preds': [], 'true': [], 'z_rna': [], 'z_wsi': []}
                        continue
                
                loss, loss_dict = self._compute_loss(self.task, y_true_accum, y_preds_accum, z_rna_accum, z_wsi_accum)
                
                optimizer.zero_grad() 
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0) # Gradient clipping
                optimizer.step()
                
                epoch_losses.append(float(loss.detach().item()))
                accum_dict = {'preds': [], 'true': [], 'z_rna': [], 'z_wsi': []}
            
            # --- Epoch metrics ---
            avg_train_loss = np.mean(epoch_losses) if epoch_losses else np.nan
            history['train_loss'].append(avg_train_loss)
            self.logger.info(f"- Train loss: {avg_train_loss:.4f}")

            # EARLY STOPPING (mode-dependent) based on validation metric or train loss
            if use_val_based_stopping:
                # --- Validation-based early stopping (original behavior) ---
                val_epoch = (epoch + 1) % validate_every == 0 or (epoch + 1) == n_epochs
                if val_epoch:
                    val_loss, val_loss_dict, val_metric = self.eval_model(model, val_df)
                    history['val_loss'].append(val_loss)
                    history['val_metric'].append(val_metric)

                    self.logger.info(f"Epoch {epoch+1}/{n_epochs}: train_loss={avg_train_loss:.4f}, {early_stopping_metric}={val_metric:.4f}")

                    # Check improvement
                    current_metric = val_metric
                    if compare_fn(current_metric, best_metric):
                        best_metric = current_metric
                        best_state = copy.deepcopy(model.state_dict())
                        patience_counter = 0
                        self.logger.info(f"  ✓ Val {early_stopping_metric} improved to {best_metric:.4f}")
                    else:
                        patience_counter += 1
                        self.logger.info(f"  ✗ No improvement (patience: {patience_counter}/{ES_patience})")
                        if ES_patience is not None and patience_counter >= ES_patience:
                            self.logger.info(f"Early stopping at epoch {epoch+1} (val {early_stopping_metric} plateaued)")
                            break
            else:
                # --- Train loss-based early stopping (new behavior for small data) ---
                current_metric = avg_train_loss
                if compare_fn(current_metric, best_metric):
                    best_metric = current_metric
                    best_state = copy.deepcopy(model.state_dict())
                    patience_counter = 0
                    self.logger.info(f"  ✓ Train loss improved to {best_metric:.4f}")
                else:
                    patience_counter += 1
                    self.logger.info(f"  ✗ No improvement (patience: {patience_counter}/{ES_patience})")
                    if ES_patience is not None and patience_counter >= ES_patience:
                        self.logger.info(f"Early stopping at epoch {epoch+1} (train loss plateaued)")
                        break
            if scheduler is not None:
                scheduler.step()
                current_lr = optimizer.param_groups[0]['lr']
                self.logger.info(f"  LR: {current_lr:.2e}")                 
            # --- Save checkpoints (optional) ---
            # if save_every is not None and save_every > 0:
            #     if (epoch + 1) % save_every == 0 or (epoch + 1) == n_epochs:
            #         checkpoint_dir = self.output_dir / "checkpoints"
            #         checkpoint_dir.mkdir(parents=True, exist_ok=True)
            #         checkpoint_path = checkpoint_dir / f"model_epoch_{epoch+1}.pt"
                    
            #         ckp_dict = {'model_state_dict': model.state_dict(),
            #                 'config': self.cfg,
            #                 'timestamp': datetime.now().isoformat()}
            #         torch.save(ckp_dict, checkpoint_path)
                    
            #         self.logger.info(f"Checkpoint saved to: {checkpoint_path}")
            if save_every is not None and save_every >= 0:
                checkpoint_dir = self.output_dir / "checkpoints"
                checkpoint_dir.mkdir(parents=True, exist_ok=True)

                def _save_supervised_ckpt(tag: str):
                    ckp_path = checkpoint_dir / f"model_{tag}.pt"
                    torch.save({'model_state_dict': model.state_dict(),
                                'config': self.cfg,
                                'timestamp': datetime.now().isoformat()}, ckp_path)
                    self.logger.info(f"Checkpoint saved to: {ckp_path}")

                if save_every == 0:
                    # save on improvement (any ES mode) or at last epoch (no ES)
                    if patience_counter == 0 and best_state is not None:    # ES metric just improved
                        _save_supervised_ckpt(f"best_epoch{epoch+1}")
                    elif (epoch + 1) == n_epochs and best_state is None:    # no ES → save final
                        _save_supervised_ckpt("last")
                else:
                    if (epoch + 1) % save_every == 0 or (epoch + 1) == n_epochs:
                        _save_supervised_ckpt(f"epoch{epoch+1}")
                
        # Restore best model
        restore_best = ES_patience is not None and ES_patience < n_epochs
        if restore_best and best_state is not None:
            model.load_state_dict(best_state)
            self.logger.info(f"Restored best model ({early_stopping_metric}: {best_metric:.4f})")
        
        return model, best_metric

    def supervised_pretrain_on_source(
            self,
            train_df: pd.DataFrame,
            val_df: pd.DataFrame,
            model: nn.Module,
            n_epochs: int = 30,
            batch_size_accum: int = 16,
            batch_size: int = 1,
            ES_patience: int = 10,
            min_delta:float = 0.0001,
            # val_ratio: float = 0.15,
            scheduler_name: str = 'reduce_on_plateau',
            validate_every: int = 1,
            save_every:int = 1
        ):
        """
        Pre-train model on source cohorts with supervised learning. Uses self.val_df (set by ExperimentRunner)
        for val-based early stopping. self.index_df already excludes val patients.
        - ES_patience: number of epochs with no improvement on val metric before Early Stopping
        """        
        self.logger.info("="*60)
        self.logger.info(f"PRE-TRAINING on source cohorts: {self.source_cohorts}")
        self.logger.info("="*60)
        
        # index_df = source_train + target; filter to source only for training
        # train_df = self.index_df[self.index_df['project_id'].isin(self.source_cohorts)].copy() # source_val_df already separated 
        
        n_train_pats = train_df['patient_id'].nunique()
        n_val_pats = val_df['patient_id'].nunique() if val_df is not None else 0
        self.logger.info(f"Train: {n_train_pats} patients | Val: {n_val_pats} patients")
                
        
        model = copy.deepcopy(model).to(self.device)
        optimizer = self._get_optimizer_from_config(model, 'train.pretrain.optimizer')
        scheduler = self._get_scheduler(optimizer, scheduler_name, n_epochs)
        
        pretrained_model, best_val_metric = self._train_supervised(model, train_df, val_df, optimizer, scheduler, n_epochs, batch_size, batch_size_accum, ES_patience, min_delta, validate_every, save_every)
        
        
        self.logger.info("Pre-training completed ✅")
        
        return pretrained_model, best_val_metric
    
    def direct_learning_and_test(self,
                                       model: nn.Module,
                                       train_df: pd.DataFrame,
                                       test_df: pd.DataFrame = None,   
                                       # cohort: str,
                                       test_ratio: float = 0.2,
                                       n_reps: int = 1,
                                       n_episodes: int = 25,
                                       episode_size: int = 20,
                                       uncensored_ratio: float = None,
                                       n_epochs: int = 30,
                                       batch_size_accum: int = 16,
                                       ES_patience: int = 10,
                                       min_delta:float = 1e-4,
                                       validate_every: int = 1):
        """
        Direct learning baseline: Train from scratch on small target episodes using FIXED_SPLIT method
        (i.e. split into train/test and sample episodes from train).
        
        Args:
        - train_df: DataFrame already filtered to the target cohort (single cohort)
        - val_df: DataFrame for validation (optional)
        - test_ratio: ratio of patients to put in fixed test set (e.g.

        Protocol:
            1. Split target cohort into train/test (like fixed_split)
            2. Sample episodes from train split
            3. For each episode: 
                - train model from scratch using supervised training
                - Evaluate on fixed test set
            4. Avg over episodes and repetitions
        
        This tests: "Can we learn from scratch on 20 patients without meta-learning?"
        """
        # from sklearn.model_selection import train_test_split
        
        cohort = train_df['project_id'].iloc[0]  # get cohort name from df (already filtered to target)

        self.logger.info("=" * 60)
        self.logger.info(f"DIRECT LEARNING on target episodes: {cohort}")
        self.logger.info("=" * 60)
        
        assert train_df['project_id'].nunique() == 1, "Train DF should already be filtered to the target cohort"
        assert test_df['project_id'].nunique() == 1, "Test DF should already be filtered to the target cohort"
        assert set(train_df['project_id']) == set(test_df['project_id']), "Train and test cohort should be the same"
        
        
        base_model = copy.deepcopy(model).to(self.device)
        self.logger.info("Evaluating base model (before adaptation):")
        _, _, test_metric_base = self.eval_model(base_model, test_df)
        survival = self.task == "survival"
        init_model = base_model                                   # untouched random init (base_model is reassigned below)
        base_preds = self._last_preds if survival else None

        # --- 3. Train from scratch on target episodes ---
        all_test_metrics = []
        all_test_ibs, all_test_ibs_base = [], []
        test_metric_name = self._get_early_stop_metric(test_df)

        for rep in range(n_reps):
            self.logger.info(f"===== Repetition {rep+1}/{n_reps}")
            rep_test_metrics, rep_ibs, rep_ibs_base = [], [], []
            
            for epi in range(n_episodes):
                self.logger.info(f"  Episode {epi+1}/{n_episodes}")
                
                # Sample episode from train split                
                epi_ids = self.sample_task(df = train_df,
                                           mode = 'by_cohort',          # target episodes must come only from target cohort
                                           n_patients = episode_size,
                                           uncensored_ratio = uncensored_ratio,
                                           max_tries = 100)
                
                epi_df = train_df[train_df[self.patient_col].isin(epi_ids)].copy()
                
                self.logger.info(f"    Training from scratch on {len(epi_ids)} patients ({len(epi_df)} slides)")
                
                # --- Train from scratch (no pre-init, no val split for such small data) ---
                base_model = copy.deepcopy(model).to(self.device)
                optimizer = self._get_optimizer_from_config(base_model, 'train.direct.optimizer')
                
                trained_model, _ = self._train_supervised(
                    model=base_model,
                    train_df=epi_df,
                    val_df=None,  # No validation for such small episodes
                    optimizer=optimizer,
                    scheduler=None,
                    n_epochs=n_epochs,
                    batch_size=1,
                    batch_size_accum=batch_size_accum,
                    ES_patience=ES_patience, 
                    min_delta=min_delta, 
                    validate_every=validate_every,  # Never validate
                    save_every=None  # Don't save checkpoints
                )
                
                # Eval on fixed test set
                _, _, v = self.eval_model(trained_model, test_df)
                rep_test_metrics.append(v)
                if survival:   # IBS: trained model, and random init calibrated on the same episode
                    rep_ibs.append(self._ibs(trained_model, epi_df, self._last_preds))
                    rep_ibs_base.append(self._ibs(init_model, epi_df, base_preds))
            
            all_test_metrics.append(rep_test_metrics)
            if survival:
                all_test_ibs.append(rep_ibs)
                all_test_ibs_base.append(float(np.mean(rep_ibs_base)))
                self.logger.info(f"  Rep {rep+1}: IBS base {np.mean(rep_ibs_base):.4f} -> trained {np.mean(rep_ibs):.4f}")
        
        # --- 4. Aggregate ---
        test_metric_arr = np.array(all_test_metrics)
        test_metric_mean = float(np.mean(test_metric_arr))
        test_metric_std = float(np.std(test_metric_arr))
        
        self.logger.info(f"\nDirect learning train+test completed ✅")
        self.logger.info(f"  {test_metric_name}: {test_metric_mean:.4f} ± {test_metric_std:.4f}")
        
        # --- 5. Save ---
        summary = {
            "cohort_test": cohort,
            "learning" : "direct",
            "eval_type": "direct_learning",
            "adaptation_method": "finetune",
            "test_ratio": test_ratio,
            "n_episodes": n_episodes,
            "episode_size": episode_size,
            "test_metric_base": float(test_metric_base),
            "test_metric_mean": test_metric_mean,
            "test_metric_std": test_metric_std,
            "raw_test_metrics": all_test_metrics,
        }
        if survival:   # integrated Brier score (IPCW, Breslow baseline on each episode); lower = better
            ibs_raw = np.array(all_test_ibs)                  # (n_reps, n_episodes)
            ibs_base = np.array(all_test_ibs_base)            # (n_reps,)
            summary.update({"test_ibs_base": float(ibs_base.mean()), "test_ibs_mean": float(ibs_raw.mean()),
                            "test_ibs_std": float(ibs_raw.std()), "test_ibs_delta": float((ibs_raw.mean(1) - ibs_base).mean()),
                            "raw_test_ibs": ibs_raw.tolist(), "test_ibs_base_per_rep": ibs_base.tolist()})

        
        results_path = self.output_dir / "results"
        results_path.mkdir(parents=True, exist_ok=True)
        pd.to_pickle(summary, results_path / "direct_learning_results.pkl")
        self.logger.info(f"Results saved to: {results_path}")
        
        return summary


    # ---- Evaluation methods -----
    @torch.no_grad()
    def _eval_classif_model(self, model, df, batch_size=None):
        """
        Evaluate model on a binary classification task.
        y[:, 0] is the binary label (0/1).
        Returns (loss, loss_dict, auroc).
        """
        from sklearn.metrics import roc_auc_score
        from camel.training.losses import classification_loss

        model = copy.deepcopy(model).to(self.device)
        model.eval()

        ds = self._build_dataset(df)
        
        dl = self._make_loader(ds, shuffle=False)

        all_logits = [] # y_pred
        all_labels = [] # y_true

        for x, y, _meta in dl:
            x_rna = x.get("rna")
            x_wsi = x.get("wsi")
            if x_rna is not None:
                x_rna = x_rna.to(self.device)
            if x_wsi is not None:
                x_wsi = x_wsi.to(self.device)
            y = y.to(self.device)

            logits, _ = model(x_rna, x_wsi, return_embeds=True)
            all_logits.append(logits.view(-1).detach().cpu())
            all_labels.append(y[:, 0].detach().cpu())

        all_logits = torch.cat(all_logits)   # (N,)
        all_labels = torch.cat(all_labels)   # (N,)

        loss = classification_loss(all_labels, all_logits)
        loss_dict = {"bce": loss.detach(), "cosine": torch.tensor(0.0)}

        # AUROC — needs probabilities, not logits
        probs = torch.sigmoid(all_logits).numpy()
        labels_np = all_labels.numpy().astype(int)

        n_pos = labels_np.sum()
        n_neg = len(labels_np) - n_pos
        if n_pos == 0 or n_neg == 0:
            self.logger.warning("AUROC undefined: only one class present in eval set. Returning 0.5.")
            auroc = 0.5
        else:
            auroc = float(roc_auc_score(labels_np, probs))

        self.logger.info(f"  bce_loss: {float(loss):.4f} | auroc: {auroc:.4f} (n={len(labels_np)}, pos={n_pos}, neg={n_neg})")
        return float(loss.item()), {k: float(v) for k, v in loss_dict.items()}, auroc
    

    def _eval_surv_model(self, model, df, batch_size=None):
        """
        Old _eval_surv_model
        Evaluate model on 'df' using TorchSurv's ConcordanceIndex.
        Expects y[:,0]=time, y[:,1]=event (1=event, 0=censored). Higher score = higher risk.
        """
        model = copy.deepcopy(model).to(self.device)
        model.eval()
        
        ds = self._build_dataset(df)
        # batch_size = len(ds) if batch_size is None else batch_size
        dl = self._make_loader(ds, shuffle=False)
        
        accum_dict = {'all_preds': [], 'all_y':[], 'all_times':[], 'all_events':[], 'z_rna':[], 'z_wsi':[], 'pids': []}
        
        with torch.no_grad():
            for batch_n, (x, y, _meta) in enumerate(dl):
                x_rna = x.get('rna')
                x_wsi = x.get('wsi')

                if x_rna is not None:
                    x_rna = x_rna.to(self.device)
                if x_wsi is not None:
                    x_wsi = x_wsi.to(self.device)
                y = y.to(self.device)

                y_pred, embeds = model(x_rna, x_wsi, return_embeds=True)
                
                y_pred = y_pred.view(-1)
                
                # Store
                accum_dict['all_preds'].append(y_pred.detach().cpu())
                accum_dict['all_y'].append(y.detach().cpu())
                accum_dict['all_times'].append(y[:, 0].detach().cpu())
                accum_dict['all_events'].append(y[:, 1].detach().cpu())
                accum_dict['pids'].extend(map(str, _meta['patient_id']))
                if 'rna' in embeds:
                    accum_dict['z_rna'].append(embeds['rna'].detach().cpu())
                if 'wsi' in embeds:
                    accum_dict['z_wsi'].append(embeds['wsi'].detach().cpu())
            
            # after loop - concatenate
            y_preds_accum = torch.cat(accum_dict['all_preds'], 0).to(self.device)                
            times_accum  = torch.cat(accum_dict['all_times'], 0).to(self.device)                
            events_accum = torch.cat(accum_dict['all_events'], 0).bool().to(self.device)        
            y_true_accum = torch.cat(accum_dict['all_y'], dim=0).to(self.device)
            # keep this call's predictions for the integrated Brier score (see _ibs)
            self._last_preds = (y_preds_accum.cpu(), events_accum.cpu(), times_accum.cpu().float())
            self._last_pids = np.asarray(accum_dict['pids'])     # patient of each row (paired bootstrap, patient-level C)
            
            z_rna_accum = (torch.cat(accum_dict['z_rna'], dim=0).to(self.device) if len(accum_dict['z_rna']) > 0 else None)
            z_wsi_accum = (torch.cat(accum_dict['z_wsi'], dim=0).to(self.device) if len(accum_dict['z_wsi']) > 0 else None)

            if (events_accum == 1).sum().item() == 0:
                raise RuntimeError("No events in current cumulated batch! Exiting evaluation")

            # ---- loss + C-index ----
            loss, loss_dict = self._compute_loss(self.task, y_true_accum, y_preds_accum, z_rna_accum, z_wsi_accum)
            cindex = ConcordanceIndex()                # default: Harrell’s C
            # c = cindex(y_preds_accum.to('cpu'), events_accum.to('cpu'), times_accum.to('cpu'))          # returns scalar tensor
            try:
                c = cindex(y_preds_accum.to('cpu'), events_accum.to('cpu'), times_accum.to('cpu'))      # returns scalar tensor
            except ValueError:   # no comparable pairs (e.g. tiny support set whose only event has the longest follow-up)
                c = torch.tensor(float("nan"))

            keys_str = " ".join([f"{k}={loss_dict[k]:.4f}" for k in loss_dict])
            self.logger.info(f"  loss: {loss:.4f} ({keys_str}) | c-index: {c:.4f}")

        return (float(loss.item()), {k: float(v) for k, v in loss_dict.items()}, float(c.item()))

    def eval_model(self, model, df, batch_size=None):
        """Dispatch to task-appropriate eval. Returns (loss, loss_dict, metric)."""
        task = self.cfg.get("task", "survival")
        if task == "survival":
            return self._eval_surv_model(model, df, batch_size)
        elif task == "classification":
            return self._eval_classif_model(model, df, batch_size)  # to implement
        else:
            raise ValueError(f"Unknown task '{task}'")
        
    # ---- Target adaptation (shared by DL / PFL / MeL) -----
    def _adapt_model(self, base_model: nn.Module, train_df: pd.DataFrame, adaptation_method: str) -> nn.Module:
        """
        Single-episode adaptation: run the stages of `adaptation_method` (see training/adaptation.py)
        on a copy of base_model. The returned model has the same architecture and trainable flags as
        base_model (LoRA adapters, if any, are merged into the encoder weights).
        """
        model = copy.deepcopy(base_model).to(self.device)
        allowed = trainable_names(model)            # respects encoders frozen at build time

        for stage in build_stages(adaptation_method, self.cfg["adaptation"]):
            if stage.scope == "lora":
                wrapped = inject_lora(model, **stage.params["lora"])
                self.logger.info(f"    [adapt:{adaptation_method}] LoRA on {len(wrapped)} layers: {wrapped}")
            n_trainable = set_trainable(model, stage.scope, allowed)
            self.logger.info(f"    [adapt:{adaptation_method}/{stage.name}] scope={stage.scope} | "
                             f"trainable params={n_trainable:,} | "
                             + (f"steps={stage.params['steps']}" if stage.uses_steps else f"epochs={stage.params['epochs']}"))
            model = self._run_adapt_stage(model, train_df, stage)

        merge_lora(model)                           # no-op for non-LoRA methods
        set_trainable(model, "all", allowed)
        return model

    def _run_adapt_stage(self, model: nn.Module, train_df: pd.DataFrame, stage: AdaptStage) -> nn.Module:
        """Run one stage: K full-batch steps (`steps`) or a supervised loop with early stopping (`epochs`)."""
        p = stage.params
        optimizer_path = f"{stage.cfg_path}.optimizer"
        batch_accum = p.get("batch_accum")          # None -> whole episode in one optimisation step

        if stage.uses_steps:
            return self.inner_task_train(model=model, train_df=train_df, optimizer_config_path=optimizer_path,
                                         k_steps=int(p["steps"]), batch_size=batch_accum)

        es_mode = self._adapt_early_stopping_mode()
        model, _ = self._train_supervised(
            model=model,
            train_df=train_df,
            val_df=self.val_df if es_mode == "source_val" else None,
            optimizer=self._get_optimizer_from_config(model, optimizer_path),
            scheduler=None,
            n_epochs=int(p["epochs"]),
            batch_size=1,
            batch_size_accum=batch_accum,
            ES_patience=None if es_mode == "none" else int(p.get("early_stop_patience", 10)),
            min_delta=float(p.get("min_delta", 1e-4)),
            save_every=None)
        return model

    def _adapt_early_stopping_mode(self) -> str:
        """
        adaptation.early_stopping (shared by all methods/strategies):
          'train_loss' – stop when the episode loss plateaus (restores lowest-loss state)
          'source_val' – stop on source-validation metric (default when unset: previous PFL behaviour)
          'none'       – fixed budget, return the last state
        """
        mode = self.cfg["adaptation"].get("early_stopping") or "source_val"
        if mode not in EARLY_STOPPING_MODES:
            raise ValueError(f"adaptation.early_stopping='{mode}'. Valid: {EARLY_STOPPING_MODES}")
        return mode

    def _split_target(self, df: pd.DataFrame, test_ratio: float, seed: int):
        """Stratified patient-level train/test split of the target cohort."""
        patients = df[[self.patient_col, self._strat_col]].drop_duplicates(subset=[self.patient_col])
        train_pats, test_pats = train_test_split(patients[self.patient_col].values, test_size=test_ratio,
                                                 stratify=patients[self._strat_col].values, random_state=seed)
        return df[df[self.patient_col].isin(train_pats)].copy(), df[df[self.patient_col].isin(test_pats)].copy()

    def _sample_target_episodes(self, train_df: pd.DataFrame, n: int, size: int, uncensored_ratio, seed: int) -> list:
        """
        Draw n target episodes with a DEDICATED generator seeded by `seed`, so every
        (training strategy x adaptation method) run sees exactly the same episodes, whatever
        happened to self.rng before (e.g. meta-training consumes it). With seed = experiment.seed
        this reproduces the episodes of the previous implementation (fresh self.rng).
        """
        rng = np.random.default_rng(seed)
        return [self._sample_patients_from_pool(train_df, size, uncensored_ratio, rng=rng) for _ in range(n)]

    def _ibs(self, model, calib_df, test_preds, n_times: int = 50, q=(0.1, 0.8)) -> float:
        """
        Integrated Brier score with IPCW (torchsurv), on the same rows as the C-index.
        Cox output = log relative hazard, so the baseline survival is estimated with Breslow on `calib_df`
        (the adaptation episode = the only target labels a few-shot method may use):
            S_i(t) = S0(t) ** exp(risk_i)
        Evaluated on n_times points between the q-quantiles of the test follow-up; censoring weights from the test set.
        test_preds: self._last_preds right after eval_model(model, test_df). Lower is better.
        The computation is camel.training.paired_bootstrap.ibs (also used by the paired bootstrap of the IBS).
        """
        return ibs_score(*test_preds, *self._calib_preds(model, calib_df)[1:], n_times=n_times, q=q)

    def _calib_preds(self, model, calib_df):
        """Predictions of `model` on the calibration rows (the adaptation episode): (pids, risk, event, time),
        one entry per slide row. Used for the Breslow baseline of the IBS; saved in test_predictions.pkl
        (rep['calib']) so that the IBS can be bootstrapped offline."""
        self._eval_surv_model(model, calib_df)
        risk, event, time = self._last_preds
        return self._last_pids, risk, event, time

    def _fixed_split_test(self,
                          model: nn.Module,
                          df: pd.DataFrame,
                          adaptation_method: str,
                          test_ratio: float = 0.2,
                          n_reps: int = 1,
                          n_episodes: int = 25,
                          episode_size: int = 20,
                          uncensored_ratio: float = None):
        """
        Repeated fixed-split protocol. Repetition r uses seed_r = experiment.seed + r to
          1. split the target into train/test (stratified, new test patients each repetition),
          2. evaluate the un-adapted model on that test set (zero-shot),
          3. sample n_episodes episodes from that train split, adapt on each, evaluate on that test set.
        The same seed_r is used by every strategy / method, so results stay paired per (rep, episode).
        Rep 0 is identical to the previous single-split protocol.

        Args:
        - df: target DataFrame already filtered to the target cohort (single cohort)
        """
        if model is None:
            raise ValueError("No model provided.")
        cohort = df['project_id'].iloc[0]
        seed = int(self.cfg.get('experiment', {}).get('seed', 42))
        base_model = copy.deepcopy(model).to(self.device)

        reps = []
        for r in range(n_reps):
            seed_r = seed + r
            train_df, test_df = self._split_target(df, test_ratio, seed_r)
            n_test_events = int(test_df.drop_duplicates(self.patient_col)[self.event_col].sum()) if self.task == "survival" else None
            self.logger.info(f"===== Rep {r + 1}/{n_reps} (seed {seed_r}) | target '{cohort}': "
                             f"{train_df[self.patient_col].nunique()} train / {test_df[self.patient_col].nunique()} test patients"
                             + (f" ({n_test_events} events)" if n_test_events is not None else "")
                             + f" | adaptation: {adaptation_method}")
            if n_test_events == 0:
                raise RuntimeError(f"Test set has 0 events for cohort '{cohort}' (rep {r}).")

            # --- Zero-shot on this repetition's test set ---
            self.logger.info("Evaluating base model (before adaptation):")
            _, _, base_r = self.eval_model(base_model, test_df)
            survival = self.task == "survival"
            base_preds = self._last_preds if survival else None
            base_pids = self._last_pids if survival else None

            # --- Episodic adaptation + evaluation ---
            episodes = self._sample_target_episodes(train_df, n_episodes, episode_size, uncensored_ratio, seed_r)
            metrics_r, ibs_r, ibs_base_r, adapted_risk_r, calib_r = [], [], [], [], []
            for i, epi_ids in enumerate(episodes):
                self.logger.info(f"  Rep {r + 1}/{n_reps} | Episode {i + 1}/{n_episodes}")
                torch.manual_seed(seed + 10_000 * r + i)     # paired dropout/shuffling across methods (rep 0: seed + i)
                epi_df = train_df[train_df[self.patient_col].isin(epi_ids)].copy()
                adapted_model = self._adapt_model(base_model, epi_df, adaptation_method)
                _, _, test_metric = self.eval_model(adapted_model, test_df)
                metrics_r.append(test_metric)
                if survival:   # IBS: adapted model, and base model calibrated on the same episode
                    assert np.array_equal(self._last_pids, base_pids), "base/adapted test rows differ"
                    adapted_preds = self._last_preds
                    adapted_risk_r.append(adapted_preds[0].numpy().astype(np.float64))
                    # each model's own risks on the episode rows -> its Breslow baseline (kept for the IBS bootstrap)
                    cal_pid, cal_a, cal_ev, cal_tm = self._calib_preds(adapted_model, epi_df)
                    cal_pid_b, cal_b, _, _ = self._calib_preds(base_model, epi_df)
                    assert np.array_equal(cal_pid, cal_pid_b), "base/adapted episode rows differ"
                    ibs_r.append(ibs_score(*adapted_preds, cal_a, cal_ev, cal_tm))
                    ibs_base_r.append(ibs_score(*base_preds, cal_b, cal_ev, cal_tm))
                    calib_r.append({"pids": cal_pid, "time": cal_tm.numpy(), "event": cal_ev.numpy().astype(int),
                                    "base": cal_b.numpy().astype(np.float64), "adapted": cal_a.numpy().astype(np.float64)})
                del adapted_model

            self.logger.info(f"  Rep {r + 1}: base {base_r:.4f} -> adapted {np.mean(metrics_r):.4f} ± {np.std(metrics_r):.4f}"
                             + (f" | IBS base {np.mean(ibs_base_r):.4f} -> adapted {np.mean(ibs_r):.4f}" if survival else ""))
            reps.append({"seed": seed_r, "base": float(base_r), "metrics": metrics_r,
                         "ibs_base": float(np.mean(ibs_base_r)) if survival else None, "ibs": ibs_r,
                         "ibs_base_episodes": ibs_base_r,
                         "n_train": int(train_df[self.patient_col].nunique()),
                         "n_test": int(test_df[self.patient_col].nunique()),
                         "test_ids": sorted(map(str, test_df[self.patient_col].unique())),
                         "episodes": [list(map(str, e)) for e in episodes]})
            if survival:   # test-set predictions, same rows/order for base and every adapted model
                reps[-1]["preds"] = {"pids": base_pids, "time": base_preds[2].numpy(), "event": base_preds[1].numpy().astype(int),
                                     "base": base_preds[0].numpy().astype(np.float64), "adapted": np.stack(adapted_risk_r),
                                     "calib": calib_r}         # episode rows of every episode (Breslow baseline of the IBS)

        # --- Aggregate & save ---
        raw = np.array([rep["metrics"] for rep in reps])                 # (n_reps, n_episodes)
        base = np.array([rep["base"] for rep in reps])                   # (n_reps,)
        delta_per_rep = raw.mean(axis=1) - base
        self.logger.info(f"\nEval completed ✅  ({adaptation_method}, {n_reps} split(s) x {n_episodes} episodes)")
        self.logger.info(f"  Before adaptation: {base.mean():.4f}" + (f" (per split: {np.round(base, 4).tolist()})" if n_reps > 1 else ""))
        self.logger.info(f"  After adaptation:  {raw.mean():.4f} ± {raw.std():.4f} | Δ per split: {np.round(delta_per_rep, 4).tolist()}")

        boot = None                                       # paired bootstrap (survival + adaptation.bootstrap.enabled)
        summary = {
            "cohort_test": cohort,
            "eval_type": "fixed_split",
            "adaptation_method": adaptation_method,
            "adaptation_cfg": copy.deepcopy(self.cfg["adaptation"]["adapt_method_params"][adaptation_method]),
            "early_stopping": self._adapt_early_stopping_mode(),     # only used by `epochs` stages
            "test_ratio": test_ratio,
            "n_reps": n_reps,
            "rep_seeds": [rep["seed"] for rep in reps],
            "n_train_patients": reps[0]["n_train"],
            "n_test_patients": reps[0]["n_test"],
            "test_metric": self._get_early_stop_metric(df),
            # grand means (keys unchanged: logged by main_wandb)
            "test_metric_base": float(base.mean()),
            "test_metric_mean": float(raw.mean()),
            "test_metric_std": float(raw.std()),
            # per-split detail
            "test_metric_base_per_rep": base.tolist(),
            "test_metric_mean_per_rep": raw.mean(axis=1).tolist(),
            "test_metric_delta_per_rep": delta_per_rep.tolist(),
            "raw_test_metrics": raw.tolist(),
            "test_patient_ids": [rep["test_ids"] for rep in reps],
            "episode_patient_ids": [rep["episodes"] for rep in reps],
        }
        if self.task == "survival":   # integrated Brier score (IPCW, Breslow baseline on each episode); lower = better
            ibs_raw = np.array([rep["ibs"] for rep in reps])                  # (n_reps, n_episodes)
            ibs_base = np.array([rep["ibs_base"] for rep in reps])            # (n_reps,)
            summary.update({"test_ibs_base": float(ibs_base.mean()), "test_ibs_mean": float(ibs_raw.mean()),
                            "test_ibs_std": float(ibs_raw.std()), "test_ibs_delta": float((ibs_raw.mean(1) - ibs_base).mean()),
                            "raw_test_ibs": ibs_raw.tolist(), "test_ibs_base_per_rep": ibs_base.tolist(),
                            "raw_test_ibs_base": [rep["ibs_base_episodes"] for rep in reps]})   # (n_reps, n_episodes)
            # Paired bootstrap CI of Δ = C_adapted − C_base (same test patients for both models; see paired_bootstrap.py)
            # adaptation.bootstrap: {enabled: true, n_boot: 1000, alpha: 0.05, seed: 0, levels: [slide, patient]}
            bcfg = self.cfg["adaptation"].get("bootstrap") or {}
            if bcfg.get("enabled", True):
                t0 = time.time()
                boot = paired_bootstrap_adaptation([rep["preds"] for rep in reps],
                                                   n_boot=int(bcfg.get("n_boot", 1000)), alpha=float(bcfg.get("alpha", 0.05)),
                                                   seed=int(bcfg.get("seed", 0)), levels=tuple(bcfg.get("levels", ("slide", "patient"))),
                                                   return_replicates=True)
                summary.update(summary_keys(boot))
                for level in ("slide", "patient"):
                    if level not in boot:
                        continue
                    b = boot[level]
                    if level == "slide":   # same torchsurv call as test_metric -> identical values
                        assert np.allclose(b["c_base"], base, atol=1e-6) and np.allclose(b["c_adapted"], raw, atol=1e-6), \
                            "bootstrap C differs from test_metric"
                        if "ibs" in b:   # same paired_bootstrap.ibs call as test_ibs_* -> identical values
                            assert np.allclose(b["ibs"]["ibs_adapted"], ibs_raw, atol=1e-6) and \
                                np.allclose(b["ibs"]["ibs_base"].mean(1), ibs_base, atol=1e-6), "bootstrap IBS differs from test_ibs"
                    self.logger.info(f"  Δ ({level}) = {b['delta']:+.4f}  {100 * (1 - boot['alpha']):.0f}% CI [{b['ci'][0]:+.4f}, {b['ci'][1]:+.4f}]"
                                     f" (patients+episodes [{b['ci_pe'][0]:+.4f}, {b['ci_pe'][1]:+.4f}]) | p = {b['p']:.3f}"
                                     f" | C base {b['c_base'].mean():.4f} [{b['ci_c_base'][0]:.4f}, {b['ci_c_base'][1]:.4f}]"
                                     f" -> adapted {b['c_adapted'].mean():.4f} [{b['ci_c_adapted'][0]:.4f}, {b['ci_c_adapted'][1]:.4f}]"
                                     f" | episodes with CI > 0: {b['n_episodes_ci_above0']}, < 0: {b['n_episodes_ci_below0']} (of {raw.size})")
                    if "ibs" in b:
                        bi = b["ibs"]
                        self.logger.info(f"  ΔIBS ({level}) = {bi['delta']:+.4f}  CI [{bi['ci'][0]:+.4f}, {bi['ci'][1]:+.4f}]"
                                         f" (patients+episodes [{bi['ci_pe'][0]:+.4f}, {bi['ci_pe'][1]:+.4f}]) | p = {bi['p']:.3f}"
                                         f" | IBS base {bi['ibs_base'].mean():.4f} [{bi['ci_ibs_base'][0]:.4f}, {bi['ci_ibs_base'][1]:.4f}]"
                                         f" -> adapted {bi['ibs_adapted'].mean():.4f} [{bi['ci_ibs_adapted'][0]:.4f}, {bi['ci_ibs_adapted'][1]:.4f}]")
                self.logger.info(f"  Paired bootstrap: B = {boot['n_boot']}, {time.time() - t0:.0f}s")
        results_path = self.output_dir / "results"
        results_path.mkdir(parents=True, exist_ok=True)
        if self.task == "survival":   # per-row predictions (base + every adapted model) for offline analysis
            pd.to_pickle([{"seed": rep["seed"], **rep["preds"]} for rep in reps], results_path / "test_predictions.pkl")
        pd.to_pickle(summary, results_path / "test_results.pkl")
        if boot is not None:   # per-resample C-indices: later analyses read them instead of recomputing the bootstrap
            save_replicates(results_path / replicates_filename(boot["n_boot"], boot["seed"]), boot["replicates"])
        self.logger.info(f"Results saved to: {results_path}")
        return summary

    def run_test(self, df: pd.DataFrame, model: nn.Module, adapt_method: str = None):
        """
        Adapt + evaluate on the target cohort.
        The method is `adaptation.method` from the config if set (same recipe for every training
        strategy), otherwise the strategy's legacy default passed by the caller ('finetune' / 'meta').
        Args:
        - df: DataFrame already filtered to the target cohort (single cohort)
        """
        adapt = self.cfg.get("adaptation", {})
        method = adapt.get("method") or adapt_method
        if method not in ADAPT_METHODS:
            raise ValueError(f"Unknown adaptation method '{method}'. Valid: {ADAPT_METHODS}")

        protocol = adapt.get("protocol", "fixed_split")
        if protocol != "fixed_split":
            raise ValueError(f"Only the 'fixed_split' protocol is implemented (got '{protocol}').")
        proto = adapt.get("protocol_params", {}).get(protocol, {})
        self.logger.info(f"Evaluation protocol: {protocol} | adaptation method: {method}")

        return self._fixed_split_test(
            model=model,
            df=df,
            adaptation_method=method,
            test_ratio=float(proto.get("test_ratio", 0.2)),
            n_reps=int(adapt.get("reps", 1)),
            n_episodes=int(proto.get("n_episodes", 25)),
            episode_size=int(proto.get("episode_size", 20)),
            uncensored_ratio=proto.get("uncensored_ratio", None))

    # -------------------------------------------------------------------------------------------

    
    def _run_metatrain_f(self, model: nn.Module, train_df, val_df) -> nn.Module:
        """Meta-training with params from config. Returns meta-trained model."""
        c = self.cfg['train']['meta']

        return self.meta_train(model, train_df=train_df, val_df=val_df,
                n_iterations_out=c['n_iterations_out'], n_tasks_out=c['n_tasks_out'],
                uncensored_ratio=c['uncensored_ratio'], batch_size_out=c['batch_size_out'],
                k_steps_inn=c['k_steps_inn'], batch_size_inn=c['batch_size_inn'],
                ES_patience=c['early_stop_patience'],
                min_delta=c['min_delta'], validate_every=c['validate_every'],
                save_checkpoint_every=self.cfg['train']['checkpoint']['save_every'],
                output_dir=self.output_dir,
        )
    
    def _run_pretrain_f(self, model: nn.Module, train_df, val_df):
        """Supervised pre-training with params from config. Returns (model, history)."""
        c = self.cfg['train']['pretrain']
        return self.supervised_pretrain_on_source(
            train_df=train_df, val_df=val_df, model=model,
            n_epochs=c['n_epochs'], batch_size_accum=c['batch_size_accum'],
            batch_size=c['batch_size'], ES_patience=c['early_stop_patience'],
            min_delta=c['min_delta'], scheduler_name=c['scheduler'],
            validate_every=c['validate_every'],
            save_every=self.cfg['train']['checkpoint']['save_every'],
        )
    
    # -------------------------------------------------------------------------------------------
    # ---- High-level train/test methods -----
    def run_direct_learning(self, model: nn.Module, mode='train_test'):
        """Baseline: Train from scratch on small target episodes. 
        df will be split into train/test (fixed_split) and we will sample episodes from train. Eval on fixed test.
        Args:
        - df: DataFrame already filtered to the target cohort (single cohort)
        - model: randomly initialized model to train on target (same architecture as used in meta-learning"""
        
        df = self.target_df.copy()  # for convenience - already filtered to target cohort in ExperimentRunner setup

        self.logger.info("=" * 60)
        self.logger.info("BASELINE: Direct learning (train RandomModel on target)")
        self.logger.info("=" * 60)
        
        if mode != 'train_test':
            raise ValueError(f"Direct learning only supports mode='train_test', but got mode='{mode}'")
        if model is None:
            raise ValueError("Must provide a (randomly initialized) model")

        # Unified path: the random init is adapted with the same recipe used for PFL / MeL.
        # Without adaptation.method, the legacy direct-learning loop below (train.direct.*) is used.
        if self.cfg.get("adaptation", {}).get("method"):
            return model, self.run_test(df, model)


        # Get config
        adapt_cfg = self.cfg.get("adaptation", {})
        protocol = adapt_cfg.get("protocol", "fixed_split")
        
        if protocol != 'fixed_split':
            raise ValueError(f"Direct learning currently only supports 'fixed_split' protocol, "
                            f"but config has protocol='{protocol}'. Please set adaptation.protocol = 'fixed_split' in your config.")
        
        proto = adapt_cfg.get("protocol_params", {}).get("fixed_split", {})
        train_cfg = self.cfg['train'].get('direct', {})

        
        
        assert df['project_id'].nunique() == 1, "DataFrame should already be filtered to the target cohort"
        cohort = df['project_id'].iloc[0]
        
        # --- 1. Filter to target cohort ---
        # target_df = self.index_df[self.index_df['project_id'] == cohort].copy()
        patients = (df[[self.patient_col, self._strat_col]]
                    .drop_duplicates(subset=[self.patient_col])
                    .reset_index(drop=True))
        patient_ids = patients[self.patient_col].values
        strat_vals = patients[self._strat_col].values
        
        if self.task == 'survival':
            self.logger.info(f"Cohort '{cohort}': {len(patient_ids)} patients, {int(strat_vals.sum())} events")
        if self.task == 'classification':
            self.logger.info(f"Cohort '{cohort}': {len(patient_ids)} patients, {int(strat_vals.sum())} positives")
        
        # --- 2. Fixed stratified train/test split of target cohort ---
        rs = int(self.cfg.get('experiment', {}).get('seed', 42))
        test_ratio = float(proto.get("test_ratio", 0.2))

        train_pats, test_pats = train_test_split(patient_ids, test_size=test_ratio, stratify=strat_vals, random_state=rs)
        
        train_df = df[df[self.patient_col].isin(train_pats)].copy()
        test_df = df[df[self.patient_col].isin(test_pats)].copy()
        self.logger.info(f"Split: {len(train_pats)} train, {len(test_pats)} test")

        
        results = self.direct_learning_and_test(
            model=model,
            train_df=train_df.copy(),       # df=self.target_df.copy()
            test_df=test_df.copy(),          # use fixed test split for validation during finetuning (early stopping)
            # exp, splitting & sampling params
            test_ratio=float(proto.get("test_ratio", 0.2)),
            n_reps=int(adapt_cfg.get("reps", 1)),
            n_episodes=int(proto.get("n_episodes", 25)),
            episode_size=int(proto.get("episode_size", 20)),
            uncensored_ratio=proto.get("uncensored_ratio", None),
            # direct learning params
            n_epochs=int(train_cfg.get("n_epochs", 30)),
            batch_size_accum=int(train_cfg.get("batch_size_accum", 32)),
            ES_patience=int(train_cfg.get("early_stop_patience", 10)),     
            min_delta=float(train_cfg.get("min_delta", 1e-4)),                        
            validate_every=int(train_cfg.get("validate_every", 1))                  
        )
        
        return model, results

    def run_pretrain_finetune(self, model: nn.Module, mode='train_test', checkpoint=None):
        """Baseline: Pre-train on source + adapt on target."""
        self.logger.info("=" * 60)
        self.logger.info("Supervised pre-training + adaptation")
        self.logger.info("=" * 60)

        if mode == 'test' and checkpoint is None:
            raise ValueError("mode='test' requires a checkpoint (--checkpoint_dir).")

        pretrain_cfg = self.cfg['train'].get('pretrain', {})
        
        pt_model=None
        results=None
        best_val_metric=None

        if checkpoint is not None:
            self.logger.info(f"Loading pre-trained model from checkpoint")
            model_ckpt = torch.load(checkpoint, map_location=self.device) 
            model.load_state_dict(model_ckpt['model_state_dict'])
            pt_model = model


        if mode in ['train', 'train_test']:
            if checkpoint is None:
                self.logger.info("Starting supervised pre-training from scratch...")
                pt_model, best_val_metric = self._run_pretrain_f(model=model, train_df=self.source_df.copy(), val_df=self.val_df.copy())

        if mode in ['test', 'train_test']:
            if pt_model is None:
                raise ValueError("No pre-trained model available for evaluation. Please provide a checkpoint or set mode='train_test' to run pre-training.")
            results = self.run_test(self.target_df.copy(), pt_model, adapt_method='finetune')

        return pt_model, results, best_val_metric 



    def run_meta_learning(self, model: nn.Module, mode='train_test', checkpoint=None):
        """Full train + test pipeline for meta-learning."""
        self.logger.info("Meta-Learning")

        if mode == 'test' and checkpoint is None:
            raise ValueError("mode='test' requires a checkpoint (--checkpoint_dir).")
        
        base_model = copy.deepcopy(model).to(self.device)
        
        mt_model = None
        results = None
        best_val_metric = None
        
        if checkpoint is not None:
            self.logger.info(f"Loading checkpoint of meta-trained model: {checkpoint}")
            base_model.load_state_dict(torch.load(checkpoint, map_location=self.device)['model_state_dict'])
            mt_model = base_model

        if mode in ['train', 'train_test']:
            if checkpoint is None:
                self.logger.info("No checkpoint provided. Starting meta-training from scratch...")
                mt_model, best_val_metric = self._run_metatrain_f(base_model, 
                                               train_df=self.source_df.copy(), 
                                               val_df=self.val_df.copy() if self.val_df is not None else None)

        if mode in ['test', 'train_test']:
            if mt_model is None:
                raise ValueError("No meta-trained model available for evaluation. Please provide a checkpoint or set mode='train_test' to run meta-training.")
            results = self.run_test(self.target_df.copy(), mt_model, adapt_method='meta') 

        return mt_model, results, best_val_metric

    def run_pretrain_metalearn(self, model: nn.Module, mode='train_test', pretrain_checkpoint=None):
        """Baseline: Pre-train on source + meta-learning on source + adapt on target."""
        self.logger.info("=" * 60)
        self.logger.info("Supervised pre-training + meta-learning + adaptation")
        self.logger.info("=" * 60)
        

        if model is None:
            raise ValueError('Model must be provided')

        mt_model = None
        results = None
        best_val_metric = None

        if mode in ['train', 'train_test']:
            if pretrain_checkpoint is None:
                self.logger.info("Starting supervised pre-training from scratch...")

                pt_model, best_val_metric = self._run_pretrain_f(model=model, train_df=self.source_df.copy(), val_df=self.val_df.copy())
            else:
                self.logger.info(f"Loading pre-trained model from checkpoint")
                model_ckpt = torch.load(pretrain_checkpoint, map_location=self.device) 
                model.load_state_dict(model_ckpt['model_state_dict'])
                pt_model = model
        
            mt_model, best_val_metric = self._run_metatrain_f(pt_model,
                                           train_df=self.source_df.copy(), 
                                           val_df=self.val_df.copy() if self.val_df is not None else None)

        if mode in ['test', 'train_test']:
            if mt_model is None:
                raise ValueError("No meta-trained model available for evaluation")
            results = self.run_test(self.target_df.copy(), mt_model, adapt_method='meta')

        return mt_model, results, best_val_metric

    

    # new
    # def run_train_val(self, train_df, val_df, model: nn.Module, learning_method: str, checkpoint=None):
    #     """
    #     Sweep phase: train using any learning method, evaluate on validation cohort/validation split from source.
    #     Target cohort is never touched. Returns (trained_model, val_metric).
    #     """
    #     val_df = val_df.copy() if val_df is not None else (self.val_df.copy() if self.val_df is not None else None)
        
    #     if val_df is None or len(val_df) == 0:
    #         self.logger.warning("No validation data available — val_metric will be NaN.")

    #     mt_model = None

    #     if learning_method == 'meta':
    #         # metatrain_config = self.cfg['train'].get('meta', {})
    #         base_model = copy.deepcopy(model).to(self.device)
    #         if checkpoint:
    #             base_model.load_state_dict(torch.load(checkpoint, map_location=self.device)['model_state_dict'])
    #             mt_model = base_model
    #         else:
    #             mt_model = self._run_metatrain_f(base_model, train_df=train_df, val_df=val_df)

    #     elif learning_method == 'pretrain':
    #         # pretrain_cfg = self.cfg['train'].get('pretrain', {})
    #         if checkpoint:
    #             model.load_state_dict(torch.load(checkpoint, map_location=self.device)['model_state_dict'])
    #             mt_model = model
    #         else:
    #             mt_model, _ = self._run_pretrain_f(model=model, train_df=train_df, val_df=val_df)

    #     elif learning_method == 'pretrain_meta':
    #         # pretrain_cfg = self.cfg['train'].get('pretrain', {})
    #         # metatrain_config = self.cfg['train'].get('meta', {})
    #         if checkpoint:
    #             model.load_state_dict(torch.load(checkpoint, map_location=self.device)['model_state_dict'])
    #             pt_model = model
    #         else:
    #             pt_model, _ = self._run_pretrain_f(model=model, train_df=train_df, val_df=val_df)

    #         mt_model = self._run_metatrain_f(pt_model, train_df=train_df, val_df=val_df)


    #     elif learning_method == 'direct':
    #         # Direct learning has no source training phase.
    #         # Evaluate the base (randomly initialized) model on val cohort as proxy.
    #         # Hyperparams that matter (lr, batch size) are swept and will affect target eval in phase 2.
    #         self.logger.warning((
    #             "Direct learning has no source cohorts for training — Using only on target cohort:"
    #             "- Train on small tasks from train set"
    #             "- Test on test set (val_metric)"))
    #         mt_model = copy.deepcopy(model).to(self.device)

    #     else:
    #         raise ValueError(f"Unknown learning_method='{learning_method}'")

    #     # Evaluate on val cohort
    #     if val_df is not None and len(val_df) > 0:
    #         _, _, val_metric = self.eval_model(mt_model, val_df)
    #         self.logger.info(f"[Sweep] Val cohort metric: {val_metric:.4f}")
    #     else:
    #         val_metric = float('nan')

    #     return mt_model, val_metric
    
    