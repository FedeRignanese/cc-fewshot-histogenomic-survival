"""
Collect fixed-split test results into one (model x target x strategy x adaptation method) table.

    python -m camel.utils.collect_adaptation_results <results_root> [--contains Exp03_adapt MM_target_TCGA-BLCA] [-o out.csv]

Scans <results_root>/**/results/test_results.pkl (+ sibling metadata.json and configs/*_config.yaml).
`episodes_hash` (test splits + episodes) must be identical across rows of the same target:
same hash = paired comparison. With reps > 1, each repetition is a different target split.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def _model_name(cfg: dict) -> str:
    mods = sorted(cfg.get("modalities", []))
    name = "WSI+RNA" if mods == ["rna", "wsi"] else f"{mods[0].upper()} only"
    lam = float(((cfg.get("train") or {}).get("loss") or {}).get("lambda_cos", 0.0))
    return name + (" contrastive" if lam > 0 else "")


def collect(root: Path, contains=()) -> pd.DataFrame:
    """contains: path substrings that must ALL appear in a result path (e.g. experiment basename, model_target)."""
    contains = [contains] if isinstance(contains, str) else list(contains)
    rows = []
    for pkl in sorted(p for p in root.rglob("results/test_results.pkl") if all(c in str(p) for c in contains)):
        run_dir = pkl.parents[1]
        res = pd.read_pickle(pkl)
        meta = json.loads((run_dir / "metadata.json").read_text())
        cfg = yaml.safe_load(next((run_dir / "configs").glob("*_config.yaml")).read_text())
        raw = np.asarray(res["raw_test_metrics"], dtype=float)                       # (n_reps, n_episodes)
        base = np.asarray(res.get("test_metric_base_per_rep", [res["test_metric_base"]] * raw.shape[0]))
        delta = raw.mean(axis=1) - base                                              # per split
        pairing = [res.get("test_patient_ids"), res.get("episode_patient_ids")]
        rows.append({
            "model": _model_name(cfg),
            "target": res["cohort_test"],
            "strategy": meta["learning_method"],
            "adaptation": res["adaptation_method"],
            "early_stopping": res.get("early_stopping"),
            "n_reps": raw.shape[0],
            "n_episodes": raw.shape[1],
            "cindex_zero_shot": base.mean(),
            "cindex_adapted_mean": raw.mean(),
            "cindex_adapted_std": raw.std(),
            "delta_mean": delta.mean(),
            "delta_sd_across_splits": delta.std(ddof=1) if delta.size > 1 else np.nan,
            "frac_splits_improved": float((delta > 0).mean()),
            "frac_episodes_improved": float((raw > base[:, None]).mean()),               # vs own split's zero-shot
            "episodes_hash": hashlib.md5(json.dumps(pairing).encode()).hexdigest()[:8] if pairing[1] else None,
            "run_dir": str(run_dir),
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--contains", nargs="*", default=[], help="keep only result paths containing ALL these strings")
    ap.add_argument("-o", "--out", type=Path, default=Path("adaptation_results.csv"))
    args = ap.parse_args()
    df = collect(args.root, args.contains)
    df.to_csv(args.out, index=False)
    print(df.drop(columns=["run_dir"]).to_string(index=False))
    for target, g in df.groupby("target"):
        if g["episodes_hash"].nunique() > 1:
            print(f"WARNING: runs on {target} used different target episodes -> comparisons are not paired.")
