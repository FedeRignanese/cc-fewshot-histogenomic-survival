"""
Extract patient-level embeddings from trained CAMEL models at the layers listed in shift_extract.yaml.

    python extract_embeddings.py --config shift_extract.yaml --list            # numbered representations
    python extract_embeddings.py --config shift_extract.yaml --dry-run         # check paths, checkpoints, layers
    python extract_embeddings.py --config shift_extract.yaml                   # extract everything
    python extract_embeddings.py --config shift_extract.yaml --only "MM|PFL" inputs
    python extract_embeddings.py --config shift_extract.yaml --index 3         # one entry (SLURM array task)

Output: <out_dir>/<name>.npz per representation (patient meta, one array per layer, run info), read by
domain_shift_representations.ipynb via shift_embeddings.load_embeddings(out_dir). Existing files are kept
unless --overwrite. "inputs" (raw RNA vector + mean-pooled CONCH features) is the last entry.
"""
import argparse
import datetime as dt
import socket
import sys
import time
import traceback
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def load_cfg(path):
    cfg = yaml.safe_load(open(path))
    res = str(cfg["paths"].get("results_root", ""))

    def sub(v):
        if isinstance(v, str):
            return v.replace("{RES}", res)
        if isinstance(v, dict):
            return {k: sub(x) for k, x in v.items()}
        if isinstance(v, list):
            return [sub(x) for x in v]
        return v
    cfg["representations"] = sub(cfg["representations"])
    if cfg.get("extraction", {}).get("inputs", True):
        cfg["representations"].append({"name": "inputs", "model": "input", "strategy": "input"})
    return cfg


def tag_of(name):
    return name.replace("|", "_").replace(" ", "_").replace("/", "-")


def input_paths(cfg, se):
    """
    RNA master + WSI paths for the model-independent inputs: paths.rna_master / paths.wsi_paths in the YAML
    if given, otherwise taken from the first run config that resolves. Raises if a path cannot be found.
    """
    rna, wsi = cfg["paths"].get("rna_master"), cfg["paths"].get("wsi_paths")
    errors = []
    for rep in cfg["representations"]:
        if (rna and wsi) or rep["model"] == "input":
            continue
        try:
            c, _, mod = se.resolve_run(rep, cfg.get("data_overrides"))
            rna = rna or (c["data"]["rna"]["master_df"] if mod in ("rna", "multimodal") else None)
            wsi = wsi or (c["data"]["wsi"]["master_paths_df"] if mod in ("wsi", "multimodal") else None)
        except Exception as e:
            errors.append(f"{rep['name']}: {type(e).__name__}: {e}")
    missing = [k for k, v in (("rna_master", rna), ("wsi_paths", wsi)) if not v]
    if missing:
        raise RuntimeError(f"inputs: no path for {missing}; set paths.{' / paths.'.join(missing)} in the YAML. "
                           f"Run configs that could not be read: {errors or 'none'}")
    for f in (rna, wsi):
        if not Path(f).exists():
            raise FileNotFoundError(f"inputs: data file not found: {f}")
    return rna, wsi


def check_rep(rep, cfg, se):
    """Resolve config / checkpoint and verify the files exist. Returns (run_cfg, checkpoint, modality)."""
    for k in ("run_dir", "config"):
        if rep.get(k) and not Path(rep[k]).exists():
            raise FileNotFoundError(f"{k} not found: {rep[k]}")
    run_cfg, ck, modality = se.resolve_run(rep, cfg.get("data_overrides"))
    if ck is not None and not Path(ck).exists():
        raise FileNotFoundError(f"checkpoint not found: {ck}")
    for f in ([run_cfg["data"]["rna"]["master_df"]] if modality in ("rna", "multimodal") else []) + \
             ([run_cfg["data"]["wsi"]["master_paths_df"]] if modality in ("wsi", "multimodal") else []):
        if not Path(f).exists():
            raise FileNotFoundError(f"data file not found: {f} (set data_overrides in the YAML)")
    return run_cfg, ck, modality


def run_one(rep, cfg, index, args, se):
    import torch
    out = Path(cfg["paths"]["out_dir"]) / f"{tag_of(rep['name'])}.npz"
    wanted = ["rna_input", "wsi_input"] if rep["model"] == "input" else (rep.get("layers") or cfg["layers"][rep["model"]])
    if out.exists() and not args.overwrite and not args.dry_run:
        import numpy as np
        have = [str(l) for l in np.load(out, allow_pickle=True)["layers"]]
        if set(wanted) <= set(have):
            print(f"[{rep['name']}] exists with all layers, skipping ({out}); use --overwrite to recompute")
            return "skipped"
        print(f"[{rep['name']}] existing file lacks {sorted(set(wanted) - set(have))}: recomputing")
    pool = cfg.get("extraction", {}).get("pool", "mean")
    info = dict(name=rep["name"], model=rep["model"], strategy=rep["strategy"], host=socket.gethostname(),
                date=dt.datetime.now().isoformat(timespec="seconds"), pool=pool,
                cohorts=sorted(index["project_id"].unique()))

    if rep["model"] == "input":
        rna, wsi = input_paths(cfg, se)
        layers = ["rna_input", "wsi_input"]
        info.update(layers=layers, rna_master=rna, wsi_paths=wsi, modality=None, checkpoint=None)
        if args.dry_run:
            print(f"[inputs] OK | layers={layers}")
            return "ok"
        E = se.extract_embeddings(None, index, layers, modality=None, rna_master=rna, wsi_paths=wsi,
                                  tag="inputs", log_every=args.log_every)
    else:
        run_cfg, ck, modality = check_rep(rep, cfg, se)
        layers = rep.get("layers") or cfg["layers"][rep["model"]]
        rna_master = run_cfg["data"]["rna"]["master_df"] if modality in ("rna", "multimodal") else None
        wsi_paths = run_cfg["data"]["wsi"]["master_paths_df"] if modality in ("wsi", "multimodal") else None
        rna_dim = se.rna_dim_from_master(rna_master) if (rna_master and ck is None) else None
        model = se.model_from_run(run_cfg, ck, seed=rep.get("seed", 0), rna_dim=rna_dim,
                                  src_dir=cfg["paths"]["camel_src"], mil_lab_dir=cfg["paths"]["mil_lab"])
        se.LayerHooks(model, layers).remove()           # fails fast on an unknown layer name
        info.update(task_sampling_mode=((run_cfg.get("train") or {}).get("meta") or {}).get("task_sampling_mode")
                    if rep["strategy"] in ("meta", "pretrain_meta") else None)
        info.update(layers=layers, modality=modality, checkpoint=model.checkpoint_path,
                    config=str(rep.get("config") or rep.get("run_dir")), seed=rep.get("seed", 0),
                    rna_master=rna_master, wsi_paths=wsi_paths)
        if args.dry_run:
            print(f"[{rep['name']}] OK | modality={modality} | checkpoint={model.checkpoint_path or 'random init'} | layers={layers}")
            return "ok"
        E = se.extract_embeddings(model, index, layers, modality=modality, rna_master=rna_master,
                                  wsi_paths=wsi_paths, device=args.device, pool=pool, tag=tag_of(rep["name"]),
                                  log_every=args.log_every)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if not E["emb"]:
        raise RuntimeError("no layer extracted; nothing saved")
    info.update(n_patients=len(E["meta"]), n_slides=int(E["meta"]["n_slides"].sum()),
                n_skipped_slides=E.get("n_skipped", 0), dims={l: int(v.shape[1]) for l, v in E["emb"].items()})
    se.save_embeddings(E, out, info)
    if E.get("n_skipped", 0):
        print(f"[{rep['name']}] WARNING: {E['n_skipped']} slides skipped (missing inputs on this node?)")
    print(f"[{rep['name']}] saved {out}")
    return "ok"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str("/camel_nki_uu_mount/CAMEL/src/camel/configs/shift_extract.yaml"))
    ap.add_argument("--only", nargs="+", help="representation names to run (e.g. 'MM|PFL' inputs)")
    ap.add_argument("--index", type=int, help="run only entry i of the list (SLURM_ARRAY_TASK_ID)")
    ap.add_argument("--list", action="store_true", help="print the numbered representations and exit")
    ap.add_argument("--dry-run", action="store_true", help="resolve paths, load checkpoints, check layers; no extraction")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--device", default=None, help="cuda | cpu (default: cuda if available)")
    ap.add_argument("--max-per-cohort", type=int, default=None, help="override cohorts.max_per_cohort (quick test)")
    ap.add_argument("--log-every", type=int, default=500)
    args = ap.parse_args(argv)

    cfg = load_cfg(args.config)
    reps = cfg["representations"]
    if args.list:
        for i, r in enumerate(reps):
            print(f"{i:2d}  {r['name']:<12} {r['model']:<15} {r['strategy']:<9} "
                  f"{r.get('run_dir') or r.get('config') or ''}")
        return 0
    if args.index is not None:
        if not 0 <= args.index < len(reps):
            print(f"--index {args.index} out of range (0..{len(reps) - 1})"); return 2
        reps = [reps[args.index]]
    if args.only:
        reps = [r for r in reps if r["name"] in args.only]
        missing = set(args.only) - {r["name"] for r in reps}
        if missing:
            print(f"unknown representation(s): {sorted(missing)}"); return 2

    sys.path[:0] = [str(cfg["paths"]["mil_lab"]), str(cfg["paths"]["camel_src"])]
    
    import shift_embeddings as se
    c = cfg["cohorts"]
    index = se.load_index(cfg["paths"]["index"], cohorts=c["source"] + c["target"], drop_cohorts=c.get("drop"),
                          max_per_cohort=args.max_per_cohort or c.get("max_per_cohort"))
    print(f"index: {len(index)} slides, {index['patient_id'].nunique()} patients, "
          f"{index['project_id'].nunique()} cohorts | host {socket.gethostname()} | out {cfg['paths']['out_dir']}")

    status = {}
    for rep in reps:
        t0 = time.time()
        try:
            status[rep["name"]] = run_one(rep, cfg, index, args, se)
        except Exception as e:
            status[rep["name"]] = f"FAILED: {type(e).__name__}: {e}"
            traceback.print_exc()
        print(f"[{rep['name']}] {status[rep['name']]} ({time.time() - t0:.0f}s)\n")
    print("summary:")
    for k, v in status.items():
        print(f"  {k:<12} {v}")
    return 1 if any(str(v).startswith("FAILED") for v in status.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
