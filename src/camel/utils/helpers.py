import logging 
import os 
import torch
import torch.nn as nn
import random
import os
import numpy as np
import pandas as pd
from pathlib import Path
import yaml



def load_config(path: str = None):
    """Load and validate configuration file from YAML."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Config file not found: {path}")
    
    with open(path, 'r') as f:
        return yaml.safe_load(f)

def set_seed(seed:int=0):
    """Set all global seeds and return a dedicated NumPy Generator."""
    random.seed(seed)                           # Python’s built-in RNG
    np.random.seed(seed)                        # NumPy’s global RNG
    os.environ["PYTHONHASHSEED"] = str(seed)    # Sets the hash seed for Python’s hash-based operations
    
    torch.manual_seed(seed)                     # Sets the seed for generating random numbers for all devices (both CPU and CUDA)
    torch.cuda.manual_seed(seed)                # Sets the seed for generating random numbers for the current GPU.
    torch.cuda.manual_seed_all(seed)
    # Recommended for CUDA reproducibility (may slow you down)
    torch.backends.cudnn.deterministic = True   # Sets the cuDNN backend to be deterministic.
    torch.backends.cudnn.benchmark = False      # Disables the cuDNN auto-tuner that selects the best algorithm for your hardware.
    
    return np.random.default_rng(int(seed))     # Return a numpy RNG instance for further use


def get_logger(filepath: str = 'experiment_log.txt', 
               logger: str = 'logger'):
    log = logging.getLogger(logger)
    
    # Clear any existing handlers (prevents stale file handlers across sequential runs)
    log.handlers.clear()
    
    log.setLevel(logging.DEBUG)
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s  |  ')

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)

    file_handler = logging.FileHandler(filepath)  # filepath is unique per run 
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)

    log.addHandler(console_handler)
    log.addHandler(file_handler)

    return log


def get_params_summary(model: torch.nn.Module):
    """
    Return detailed stats about all parameters in a model.
    Useful to verify which parts are trainable.
    """
    stats = {
        "total_params": 0,
        "total_trainable_params": 0,
        "layers": []
    }
    
    for name, p in model.named_parameters():
        num = p.numel()
        trainable = p.requires_grad
        stats["total_params"] += num
        if trainable:
            stats["total_trainable_params"] += num
        
        stats["layers"].append({
            "name": name,
            "shape": list(p.shape),
            "num_params": num,
            "trainable": trainable,
        })
    
    return stats



# ---------------------------
#   EVALUATION RESULTS
# -----------------------------


def results_to_dataframe(results, save=True, filepath=None):
    """
    Convert nested results structure to DataFrame.
    Handles variable-length trajectories gracefully.
    """
    assert 'raw_results' in results, "Missing 'raw_results' in results dict"
    res = results['raw_results']
    eval_steps_idx = results.get("eval_steps_idx", [])
    
    rows = []

    for rep_idx, rep in enumerate(res):
        for task_idx, task in enumerate(rep):
            # Validate trajectory length
            if len(task) != len(eval_steps_idx):
                print(f"Warning: Task {task_idx} in rep {rep_idx} has {len(task)} "
                      f"steps but expected {len(eval_steps_idx)}")
            
            for step_idx, (loss, loss_dict, metric) in enumerate(task):
                # Safely get eval step
                eval_step = (
                    eval_steps_idx[step_idx] 
                    if step_idx < len(eval_steps_idx) 
                    else step_idx
                )
                
                rows.append({
                    "cohort_test": results['cohort_test'],
                    "rep": rep_idx,
                    "task": task_idx,
                    "step_idx": step_idx,
                    "eval_step": eval_step,
                    "tot_loss": loss,
                    "cox": loss_dict["cox"],
                    "cosine": loss_dict["cosine"],
                    "c-index": metric,
                })

    df = pd.DataFrame(rows)

    if save and filepath is not None:
        filepath = Path(filepath)
        df.to_csv(filepath, index=False)

    return df

def extract_cindex_res(res_dic, test_cohort, save=True, filepath=None):
    row = {'cohort': [test_cohort]}
    row.update({k: [v] for k, v in res_dic.items() if 'cindex' in k})
    df = pd.DataFrame(row)
    if save and filepath is not None:
        df.to_csv(filepath, index=False)
    return df