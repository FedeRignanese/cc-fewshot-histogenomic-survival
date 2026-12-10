from __future__ import annotations
import logging
import numpy as np
import pandas as pd
import warnings
from typing import Optional, Union


def extract_patient_id(barcode: str) -> str:
    """
    More robust extraction: join first three parts of a TCGA-style barcode.
    e.g., 'TCGA-CV-A6JZ-01Z-00-DX1.XXX' -> 'TCGA-CV-A6JZ'
    """
    parts = barcode.split("-")
    if len(parts) >= 3:
        return "-".join(parts[:3])
    return barcode[:12]

def extract_sample_id(barcode: str) -> str:
    """
    More robust extraction: join first three parts of a TCGA-style barcode.
    e.g., 'TCGA-CV-A6JZ-01Z-00-DX1.XXX' -> 'TCGA-CV-A6JZ-01Z'
    """
    parts = barcode.split("-")
    if len(parts) >= 4:
        return "-".join(parts[:4])


def get_logger(filepath:str='experiment_log.txt',
               logger:str='logger'):
    logger = logging.getLogger(logger)
    logger.setLevel(logging.DEBUG)
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s  |  ')
    # Console handler for info and error logging
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    # File handler for detailed logs
    file_handler = logging.FileHandler(filepath)
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


def _rng(seed): 
    return np.random.default_rng(int(seed))


# --------------------------------------------------------------------------------------------------------------
#                                         PATIENT-LEVEL STRATIFIED TASK SAMPLING 
# --------------------------------------------------------------------------------------------------------------

# def sample_task_stratified(
#     index_df: pd.DataFrame,
#     patient_col: str = "patient_id",
#     event_col: str = "event",
#     n_patients: int = 50,
#     uncensored_ratio: float = 0.25,
#     meta_train: bool = False,
#     rng: Optional[Union[np.random.Generator, int]] = 0
    
# ):
#     """
#     Samples patients stratified by event (uncensored / censored) from index_df to create a task dataset.
#     Returns a list of patient_ids of length n_total with ~uncensored_ratio positives (event==1).
#     Works at PATIENT level and will be expanded to slides by your dataset.
#     """

#     # --- Handle RNG input  ---
#     if isinstance(rng, np.random.Generator):
#         gen = rng
#     elif isinstance(rng, (int, np.integer)):
#         gen = np.random.default_rng(rng)
#     else:
#         gen = np.random.default_rng() # non-deterministic behavior if no seed provided

#     # --- Sample patients stratified by event from specified cohorts ---
#     pats = (index_df.loc[][[patient_col, event_col]]
#             .drop_duplicates(subset=[patient_col])
#             .reset_index(drop=True))
#     pos = pats[pats[event_col] == 1][patient_col].values        # uncensored patients
#     neg = pats[pats[event_col] == 0][patient_col].values        # censored patients
#     n_pos = max(1, int(round(n_patients * uncensored_ratio)))
#     n_neg = max(0, n_patients - n_pos)
#     if len(pos) < n_pos or len(neg) < n_neg:
#         raise ValueError(f"Not enough patients to meet stratification: needed {n_pos}/{n_neg}, got {len(pos)}/{len(neg)}.")
#     pos_sel = gen.choice(pos, size=n_pos, replace=False)
#     neg_sel = gen.choice(neg, size=n_neg, replace=False)
#     out = np.concatenate([pos_sel, neg_sel])
#     gen.shuffle(out)
#     return out.tolist()


def sample_task_by_cohort(
    slid_df: pd.DataFrame,
    cohorts: list,
    task_size_patients: int = 50,
    uncensored_ratio: float = 0.25,
    rng: Optional[Union[np.random.Generator, int]] = None
):
    """
    Pick a project_id (task cancer cohort) as specified, then sample task_size_patients stratified by event.
    Returns (project_id, patient_ids).
    """
    # --- Handle RNG input  ---
    default_seed = 0
    if isinstance(rng, np.random.Generator):
        gen = rng
    elif isinstance(rng, (int, np.integer)):
        gen = np.random.default_rng(rng)
    else:
        gen = np.random.default_rng(default_seed) 
    # Pick a random cohort (task)
    task = cohorts[int(gen.integers(0, len(cohorts)))]
    task_df = slid_df[slid_df["project_id"] == task]
    # Random sample n patients with specified censoring ratio
    samples = sample_task_stratified(task_df, n_total=task_size_patients, uncensored_ratio=uncensored_ratio, rng=gen)
    return task, samples


# EXAMPLE USAGE

# META_TRAIN_COHORTS= ["TCGA-BRCA", "TCGA-HNSC", "TCGA-LUAD", "TCGA-OV"]
# TARGET_COHORT= "TCGA-KIRC"

# FULL_SLID_TABLE_DIR = '/camel_nki_uu_mount/data/05d_full_slid_table.csv'
# full_slid_df = pd.read_csv(FULL_SLID_TABLE_DIR, index_col=0)


# task_cohort, task_patients = sample_meta_task(full_slid_df,
#                                               cohorts=META_TRAIN_COHORTS,
#                                               task_size_patients=50,
#                                               uncensored_ratio=0.25)


# --------------------------------------------------------------------------------------------------------------
#                                           CROSS-VALIDATION FOLD SPLITTING
# --------------------------------------------------------------------------------------------------------------

def get_fold_split(index_df, k):
    val = index_df[index_df["fold"] == k].reset_index(drop=True)
    train = index_df[index_df["fold"] != k].reset_index(drop=True)
    return train, val

def _check_fold_integrity(index_df, logger):
    # one fold per patient
    leak = (index_df.groupby("patient_id")["fold"].nunique() > 1).sum()
    assert leak == 0, f"Leak detected: {leak} patients appear in multiple folds."
    logger.info("Checking integrity and numerosity of folds")
    # basic balance
    logger.info(index_df["fold"].value_counts().sort_index())
    # optional: per-cohort balance
    logger.info(index_df.groupby(["project_id","fold"]).size().unstack(fill_value=0))

def _factorize(s: pd.Series) -> np.ndarray:
    return pd.factorize(s.astype("category"))[0]

def make_patient_folds(
    slide_index: pd.DataFrame,
    n_folds: int = 5,
    seed: int = 19,
    time_col: str = "time",
    event_col: str = "event",
    patient_col: str = "patient_id",
    project_col: str = "project_id",
    time_bins: int = 4,
    logger: object = None,
) -> pd.DataFrame:
    """
    Assign fold IDs grouped by patient (slide_ids from same patient in same fold) and 
    (when possible) stratified by event, binned time, and project.

    Returns a COPY of slide_index with 'fold' populated in [0..n_folds-1].
    """

    # ---- checks
    for c in [time_col, event_col, patient_col, project_col]:
        if c not in slide_index.columns:
            raise ValueError(f"slide_index missing column '{c}'")

    # ---- collapse to patient-level
    pid_df = (slide_index
           .drop_duplicates(subset=[patient_col])
           [[patient_col, project_col, time_col, event_col]]
           .copy())

    # time bins for stratification
    if time_bins and time_bins > 1:
        try:
            pid_df["_tbin"] = pd.qcut(pid_df[time_col].astype(float), q=time_bins, duplicates="drop").cat.codes
        except Exception:
            warnings.warn("qcut failed; using a single time bin.")
            pid_df["_tbin"] = 0
    else:
        pid_df["_tbin"] = 0

    # combine labels (event, time-bin, project)
    y_event = pid_df[event_col].astype(int)
    y_tbin = pid_df["_tbin"].astype(int)
    y_proj = _factorize(pid_df[project_col].astype(str))   # # Assign int codes to each unique project_id (TCGA cohort)
    # Strat contains target info (event), time info (time bin) and TCGA cohort info (proj) to be able to stratify dataset according to thee 3 elements
    strat = (y_event.astype(str) + "|" + y_tbin.astype(str) + "|" + y_proj.astype(str)).values

    X = np.zeros((len(pid_df), 1))
    groups = pid_df[patient_col].values   # to group by patient_id (all slides from same patient in same fold)

    # ---- splitter
    try:
        from sklearn.model_selection import StratifiedGroupKFold
        sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        split_iter = sgkf.split(X, strat, groups=groups)
    except Exception:
        warnings.warn("StratifiedGroupKFold unavailable; falling back to GroupKFold.")
        from sklearn.model_selection import GroupKFold
        gkf = GroupKFold(n_splits=n_folds)
        split_iter = gkf.split(X, groups=groups)

    # ---- assign fold per patient
    pid2fold = {}
    for k, (_, val_idx) in enumerate(split_iter):
        # Match patient index from split, with patient_id in pid
        for pid in pid_df.iloc[val_idx][patient_col].tolist():
            pid2fold[pid] = k

    if len(pid2fold) != len(pid_df):
        raise RuntimeError("Some patients did not get a fold assignment.")

    out = slide_index.copy()
    out["fold"] = out[patient_col].map(pid2fold).astype(int)
    
    _check_fold_integrity(out, logger)
    
    return out

# EXAMPLE USAGE
# full_slid_df = pd.read_csv(args.full_slid_table_path)
# idx = make_patient_folds(full_slid_df, n_folds=args.n_folds, seed=args.seed, logger=logger)
# idx = idx.iloc[:,1:] # Drop index col
# idx.to_csv("/camel_nki_uu_mount/data/full_slid_folds.csv")
#
# for k in range(args.folds):  # e.g., 5
#     train_idx, val_idx = get_fold_split(index_df, k)
#     ds_tr = MMOSlideSet(train_idx, rna_adapter, wsi_adapter)
#     ds_va = MMOSlideSet(val_idx,   rna_adapter, wsi_adapter)
#     # DataLoaders, train, evaluate, log to wandb...


