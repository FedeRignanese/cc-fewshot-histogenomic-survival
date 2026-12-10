"""
Embedding extraction from trained CAMEL models at user-chosen layers.

    from shift_embeddings import (load_index, model_from_run, list_layers, probe_layer_shapes,
                                  extract_embeddings, to_M, LAYER_ALIASES)

A *representation* is (model checkpoint, layer). Layers are given as strings:

  any module name from list_layers(model)    output of that module, e.g. "rna_encoder.encoder.0"
  "<module>:in"                              INPUT of that module (forward pre-hook), e.g. "surv_head:in"
  "<module>@<key>"                           entry <key> of a module returning a dict/tuple of dicts
  "@input.rna" / "@input.wsi"                raw model input (RNA vector / mean-pooled CONCH patch features)
  "@embeds.rna" / "@embeds.wsi"              encoder outputs returned by MMSNet.forward (slide_feats for WSI)
  "@output"                                  the predicted risk score (1-D)
  or an alias from LAYER_ALIASES ("rna_emb", "wsi_emb", "fused", "head_hidden", "risk", ...)

Outputs with a patch axis ([B, N, D], e.g. ABMIL patch_embed) are pooled over patches (pool="mean"|"max").
Embeddings are computed per slide and averaged per patient (the unit used everywhere else in CAMEL).
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import re

LAYER_ALIASES = {
    "rna_input":   "@input.rna",                 # model-independent: raw (log-CPM) gene vector
    "wsi_input":   "@input.wsi",                 # model-independent: mean-pooled CONCH v1.5 patch features
    "rna_hidden":  "rna_encoder.encoder.1",      # after the first RNA layer + activation
    "rna_emb":     "@embeds.rna",                # RNA encoder output (what is fused)
    "wsi_patch":   "wsi_encoder.mil_model.model.patch_embed",   # ABMIL patch embedding, mean-pooled over patches
    "wsi_emb":     "@embeds.wsi",                # attention-pooled slide embedding (slide_feats)
    "fused":       "surv_head:in",               # input of the survival head = [rna_emb ; wsi_emb]
    "head_hidden": "surv_head.encoder",          # survival-head hidden layer (after activation)
    "risk":        "@output",                    # predicted log-risk
}
INPUT_LAYERS = {"@input.rna", "@input.wsi"}


def resolve(layer):
    return LAYER_ALIASES.get(layer, layer)


# ----------------------------------------------------------------------------- data
def load_index(path, cohorts=None, drop_cohorts=("TCGA-PRAD",), max_per_cohort=None, seed=0):
    """Slide-level index (project_id, patient_id, sample_id, slide_id, time, event, rna, wsi)."""
    idx = pd.read_csv(path)
    idx = idx.drop(columns=[c for c in idx.columns if c.startswith("Unnamed")])
    if drop_cohorts:
        idx = idx[~idx["project_id"].isin(drop_cohorts)]
    if cohorts:
        idx = idx[idx["project_id"].isin(cohorts)]
    for c in ("rna", "wsi"):
        if c not in idx:
            idx[c] = 1
    idx = idx.dropna(subset=["time", "event"])
    if max_per_cohort:                                  # quick pass: sample patients per cohort
        pats = idx.drop_duplicates("patient_id")
        keep = pd.concat([g.sample(min(len(g), max_per_cohort), random_state=seed)
                          for _, g in pats.groupby("project_id")])["patient_id"]
        idx = idx[idx["patient_id"].isin(set(keep))]
    return idx.reset_index(drop=True)


def _add_paths(src_dir=None, mil_lab_dir=None):
    for p in (mil_lab_dir, src_dir):
        if p and str(p) not in sys.path:
            sys.path.insert(0, str(p))


# ----------------------------------------------------------------------------- model
def modality_of(cfg):
    mods = [m.lower() for m in (cfg.get("modalities") or [])]
    if not mods:
        raise ValueError("config has no 'modalities' (use the run config saved with the checkpoint)")
    return "multimodal" if set(mods) >= {"rna", "wsi"} else mods[0]

def read_state_dict(path):
    """
    Accepts a .pt file or a checkpoints/ directory. A directory is resolved as the trainer does
    (ExperimentRunner._get_ckpt): the .pt with the highest number in the last '_' token of its name
    (= last improvement = best validation model). Not by mtime: copying a folder resets modification times.
    Returns (state_dict, path of the file actually loaded).
    """
    path = Path(path)
    if path.is_dir():
        def num(p):
            m = re.search(r"\d+", p.stem.split("_")[-1])
            if m is None:
                raise ValueError(f"cannot order checkpoint {p.name}: no number in '{p.stem.split('_')[-1]}'")
            return int(m.group())
        cands = sorted(path.glob("*.pt"), key=num)
        if not cands:
            raise FileNotFoundError(f"no .pt file in {path}")
        path = cands[-1]        # same rule as ExperimentRunner._get_ckpt
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, nn.Module):
        sd = obj.state_dict()
    elif isinstance(obj, dict):
        sd = next((obj[k] for k in ("model_state_dict", "state_dict", "model") if k in obj), obj)
        sd = sd.state_dict() if isinstance(sd, nn.Module) else sd
    else:
        raise TypeError(f"unsupported checkpoint type {type(obj)}")
    return {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}, path


def build_model(cfg, rna_dim=None, src_dir=None, mil_lab_dir=None, seed=None):
    """Rebuild MMSNet exactly as ExperimentRunner.build_model() does, from a run config."""
    _add_paths(src_dir, mil_lab_dir)
    try:                                                  
        from camel.mymodels.encoders import MLP, MILEncoder
    except ImportError:
        from camel.mymodels.encoders import MLP, MILEncoder
    from camel.mymodels.multimodal import MMSNet
    if seed is not None:
        torch.manual_seed(seed)
    mod = modality_of(cfg)
    m = cfg["models"]
    rna_enc = wsi_enc = None
    if mod in ("multimodal", "rna"):
        r = m["rna_encoder"]
        rna_enc = MLP(in_dim=int(rna_dim or r["_input_dim"]), layer_sizes=r["layer_sizes"],
                      activation=r.get("activation", "relu"), dropout=r.get("dropout", 0.0),
                      weight_init=r.get("weight_init", "xavier_normal"))
    if mod in ("multimodal", "wsi"):
        w = m["wsi_encoder"]
        wsi_enc = MILEncoder(mil_name=w["name"], num_classes=w["num_classes"],
                             mil_pretrained=bool(w.get("mil_pretrained", False)),
                             freeze_backbone=bool(w.get("freeze_backbone", False)))
    h = m["surv_head"]
    model = MMSNet(rna_enc, wsi_enc, fusion=m.get("fusion", "concat"), head_layer_sizes=h["layer_sizes"],
                   head_out_dim=h["out_dim"], head_activation=h["activation"], head_dropout=h["dropout"],
                   head_weight_init=h["weight_init"])
    return model.eval()


def model_from_run(cfg, checkpoint=None, seed=0, rna_dim=None, src_dir=None, mil_lab_dir=None, verbose=True):
    """
    Build + load weights. checkpoint=None -> randomly initialised model (torch seed `seed`): the DL starting
    point (DL draws a fresh initialisation per episode, so use several seeds). For random init the RNA input
    size must be given (rna_dim) or present in cfg models.rna_encoder._input_dim.
    The file actually loaded (a checkpoints/ directory is resolved by read_state_dict, as the trainer does)
    is stored in model.checkpoint_path (None for random init).
    """
    sd, ck_path = None, None
    if checkpoint is not None:
        sd, ck_path = read_state_dict(checkpoint)
        w = sd.get("rna_encoder.encoder.0.weight")
        rna_dim = int(w.shape[1]) if w is not None else rna_dim
    model = build_model(cfg, rna_dim=rna_dim, src_dir=src_dir, mil_lab_dir=mil_lab_dir, seed=seed)
    if sd is not None:
        missing, unexpected = model.load_state_dict(sd, strict=False)
        bad = [k for k in missing if not k.endswith("num_batches_tracked")]
        if bad or unexpected:
            raise RuntimeError(f"checkpoint/model mismatch: missing={bad[:6]} unexpected={list(unexpected)[:6]}")
        if verbose:
            print(f"loaded {ck_path}")
    elif verbose:
        print(f"random initialisation (seed={seed})")
    model.checkpoint_path = str(ck_path) if ck_path is not None else None
    return model.eval()

def list_layers(model):
    """Every named module with its type and parameter count (pick layer names from here)."""
    return pd.DataFrame([dict(layer=n, type=type(m).__name__, n_params=sum(p.numel() for p in m.parameters()),
                              n_children=len(list(m.children())))
                         for n, m in model.named_modules() if n])


# ----------------------------------------------------------------------------- hooks
def _first_tensor(out, key=None):
    if torch.is_tensor(out):
        return out
    if isinstance(out, dict):
        if key is not None:
            return out.get(key)
        return next((t for t in (_first_tensor(v) for v in out.values()) if t is not None), None)
    if isinstance(out, (tuple, list)):
        return next((t for t in (_first_tensor(v, key) for v in out) if t is not None), None)
    return None


def _pool(t, pool="mean"):
    """[N,D] or [B,N,D] patch outputs -> [B,D]; [B,D] unchanged; [B] -> [B,1]."""
    t = t.detach().float()
    if t.ndim == 3:
        t = t.max(1).values if pool == "max" else t.mean(1)
    if t.ndim == 1:
        t = t[:, None] if t.shape[0] > 1 else t[None]
    return t.reshape(t.shape[0], -1).cpu().numpy()


class LayerHooks:
    """Forward (pre-)hooks writing pooled outputs of the requested layers into self.buf."""

    def __init__(self, model, layers, pool="mean"):
        self.buf, self.handles = {}, []
        mods = dict(model.named_modules())
        for spec in layers:
            real = resolve(spec)
            if real.startswith("@"):
                continue
            name, _, where = real.partition(":")
            name, _, key = name.partition("@")
            if name not in mods:
                near = [n for n in mods if name.split(".")[-1] in n][:8]
                raise KeyError(f"layer {name!r} not in model; similar: {near} (see list_layers(model))")
            if where == "in":
                h = mods[name].register_forward_pre_hook(
                    lambda _m, inp, s=spec: self.buf.__setitem__(s, _pool(_first_tensor(inp), pool)))
            else:
                h = mods[name].register_forward_hook(
                    lambda _m, _i, out, s=spec, k=(key or None): self.buf.__setitem__(
                        s, _pool(_first_tensor(out, k), pool)))
            self.handles.append(h)

    def remove(self):
        for h in self.handles:
            h.remove()


@torch.no_grad()
def probe_layer_shapes(model, x_rna=None, x_wsi=None):
    """Run one sample; report raw output shape and pooled dimension of every module (to choose layers)."""
    shapes, handles = {}, []
    for n, m in model.named_modules():
        if n:
            handles.append(m.register_forward_hook(
                lambda _m, _i, out, s=n: shapes.__setitem__(s, _first_tensor(out))))
    model.eval()(x_rna=x_rna, x_wsi=x_wsi, return_embeds=True)
    for h in handles:
        h.remove()
    rows = []
    for n, t in shapes.items():
        rows.append(dict(layer=n, type=type(dict(model.named_modules())[n]).__name__,
                         raw_shape=tuple(t.shape) if t is not None else None,
                         pooled_dim=(_pool(t).shape[1] if t is not None else None)))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- extraction
def _cache_file(cache_dir, tag, layers, index, pool, checkpoint):
    h = hashlib.md5(json.dumps([tag, list(layers), pool, str(checkpoint),
                                sorted(index["slide_id"].astype(str))]).encode()).hexdigest()[:10]
    return Path(cache_dir) / f"emb_{tag}_{h}.npz"


@torch.no_grad()
def extract_embeddings(model, index, layers, modality, rna_master=None, wsi_paths=None, device=None,
                       pool="mean", cache_dir=None, tag="rep", checkpoint=None, log_every=500):
    """
    Forward every slide of `index` through `model` and collect the requested layers.

    model     : MMSNet, or None if only "@input.*" layers are requested
    modality  : "rna" | "wsi" | "multimodal" — the inputs fed to the model (slides lacking one are skipped)
    Returns   : dict(meta=patient-level DataFrame [patient_id, project_id, time, event, n_slides],
                     emb={layer: array [n_patients, d]}, tag=tag)
    Embeddings are averaged over a patient's slides. Cached in cache_dir (keyed on tag, layers, slides,
    checkpoint) when given: delete the .npz to force recomputation.
    """
    layers = list(layers)
    if cache_dir:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        cf = _cache_file(cache_dir, tag, layers, index, pool, checkpoint)
        if cf.exists():
            z = np.load(cf, allow_pickle=True)
            print(f"[{tag}] cached embeddings: {cf.name}")
            return dict(meta=pd.DataFrame(list(z["meta"])), emb={l: z[f"L{i}"] for i, l in enumerate(layers)}, tag=tag)

    from camel.dataset.adapters import RNAAdapter, WSIAdapter      # same loaders as the trainer
    use_rna = modality in ("rna", "multimodal") or any(resolve(l) == "@input.rna" for l in layers)
    use_wsi = modality in ("wsi", "multimodal") or any(resolve(l) == "@input.wsi" for l in layers)
    ra = RNAAdapter(rna_master) if use_rna else None
    wa = WSIAdapter(wsi_paths) if use_wsi else None
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    hooks = None
    if model is not None:
        model = model.to(device).eval()
        hooks = LayerHooks(model, layers, pool=pool)
    elif not all(resolve(l) in INPUT_LAYERS for l in layers):
        raise ValueError("model=None only supports input layers (rna_input / wsi_input)")

    sub = index
    if use_rna:
        sub = sub[sub["rna"].astype(int) == 1]
    if use_wsi:
        sub = sub[sub["wsi"].astype(int) == 1]
    rows, vecs, skipped = [], {l: [] for l in layers}, 0
    for i, r in enumerate(sub.itertuples(index=False)):
        try:
            x_rna = ra.load(r.sample_id)[None].to(device) if use_rna else None
            x_wsi = wa.load_slide(r.slide_id)[None].to(device) if use_wsi else None
        except Exception as e:                            # missing file on this node, unknown sample, ...
            skipped += 1
            if skipped <= 5:
                print(f"  [skip] {r.slide_id}: {type(e).__name__}: {str(e)[:120]}")
            continue
        out = None
        if model is not None:
            hooks.buf.clear()
            out = model(x_rna=x_rna if modality in ("rna", "multimodal") else None,
                        x_wsi=x_wsi if modality in ("wsi", "multimodal") else None, return_embeds=True)
        for l in layers:
            real = resolve(l)
            if real == "@input.rna":
                v = x_rna.float().reshape(1, -1).cpu().numpy()
            elif real == "@input.wsi":
                v = x_wsi.float().mean(1).cpu().numpy()
            elif real == "@output":
                v = _pool(out[0]).reshape(1, -1)
            elif real.startswith("@embeds."):
                v = _pool(out[1][real.split(".", 1)[1]])
            else:
                v = hooks.buf[l]
            vecs[l].append(v[0])
        rows.append(dict(slide_id=r.slide_id, patient_id=r.patient_id, project_id=r.project_id,
                         time=float(r.time), event=int(round(float(r.event)))))
        if log_every and (i + 1) % log_every == 0:
            print(f"  [{tag}] {i + 1}/{len(sub)} slides")
    if hooks:
        hooks.remove()
    if skipped:
        print(f"  [{tag}] skipped {skipped} slides with missing inputs")
    slides = pd.DataFrame(rows)
    if slides.empty:
        raise RuntimeError("no slide could be embedded (check paths / modality)")

    g = slides.groupby("patient_id", sort=False)            # patient-level aggregation
    meta = g.agg(project_id=("project_id", "first"), time=("time", "first"), event=("event", "first"),
                 n_slides=("slide_id", "size")).reset_index()
    codes = slides["patient_id"].map({p: k for k, p in enumerate(meta["patient_id"])}).values
    emb = {}
    for l in layers:
        A = np.vstack(vecs[l]).astype(np.float64)
        S = np.zeros((len(meta), A.shape[1]))
        np.add.at(S, codes, A)
        emb[l] = (S / meta["n_slides"].values[:, None]).astype(np.float32)
    print(f"[{tag}] {len(meta)} patients ({len(slides)} slides) | " +
          ", ".join(f"{l}: {emb[l].shape[1]}-d" for l in layers))
    if cache_dir:
        np.savez_compressed(cf, meta=np.array(meta.to_dict("records"), dtype=object),
                            **{f"L{i}": emb[l] for i, l in enumerate(layers)})
    return dict(meta=meta, emb=emb, tag=tag, n_skipped=skipped)


# ----------------------------------------------------------------------------- analysis container
def to_M(E, layer, source_pool, targets, reduce_dim=50, min_n=15, standardize=True, patients=None):
    """
    One (representation, layer) -> the M-dict used by the diagnostics (same keys as
    domain_shift_diagnostics.ipynb: names, raw, full_by, Xz_by, X, labels, surv, source_names, + ids).
    Standardisation and PCA (reduce_dim) are fitted on the pooled cohorts.
    patients: optional set of patient_ids to keep (e.g. the patients common to all representations,
              so that different modalities/models are compared on the same people).
    """
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    meta, X = E["meta"], np.asarray(E["emb"][layer], float)
    if patients is not None:
        m = meta["patient_id"].isin(patients).values
        meta, X = meta[m].reset_index(drop=True), X[m]
    cohorts = [c for c in list(source_pool) + list(targets) if (meta["project_id"] == c).sum() >= min_n]
    raw_by, surv_by, ids_by = {}, {}, {}
    for c in cohorts:
        m = (meta["project_id"] == c).values
        raw_by[c], ids_by[c] = X[m], meta.loc[m, "patient_id"].values
        surv_by[c] = meta.loc[m, ["time", "event"]].reset_index(drop=True)
    names = sorted(raw_by)
    pooled = np.vstack([raw_by[c] for c in names])
    var_ok = pooled.std(0) > 1e-8                         # drop constant features (dead units, 1-D risk ok)
    pooled = pooled[:, var_ok]
    Xz = StandardScaler().fit_transform(pooled) if standardize else pooled - pooled.mean(0)
    full_by, i = {}, 0
    for c in names:
        n = len(raw_by[c]); full_by[c] = Xz[i:i + n]; i += n
    npc = max(1, min(reduce_dim, Xz.shape[1], Xz.shape[0] - 1))
    pca = PCA(npc, random_state=0).fit(Xz)
    red_by = {c: pca.transform(full_by[c]) for c in names}
    return dict(names=names, source_names=[c for c in source_pool if c in names],
                targets=[c for c in targets if c in names], raw=raw_by, full_by=full_by, Xz_by=red_by,
                X=np.vstack([red_by[c] for c in names]),
                labels=np.concatenate([[c] * len(red_by[c]) for c in names]),
                surv=surv_by, ids=ids_by, layer=layer, tag=E.get("tag"), dim=X.shape[1],
                dim_used=int(var_ok.sum()), pca_var=float(pca.explained_variance_ratio_.sum()))


# ----------------------------------------------------------------------------- representation specs
MODEL_MODALITIES = {"RNA_only": ["rna"], "WSI_only": ["wsi"], "MM": ["rna", "wsi"], "MM_Contrastive": ["rna", "wsi"],
                    "MM_Cox": ["rna", "wsi"], "MM_SurvCon": ["rna", "wsi"]}


def rna_dim_from_master(path):
    """Number of gene columns in the RNA master CSV (header only)."""
    cols = pd.read_csv(path, nrows=0).columns
    return int(sum(c not in ("sample_id", "patient_id", "project_id") and not c.startswith("Unnamed") for c in cols))


def resolve_run(rep, data_overrides=None):
    """
    rep: dict with
        model      : "RNA_only" | "WSI_only" | "MM" | "MM_Contrastive"
        run_dir    : sweep run folder holding configs/*_config.yaml and checkpoints/   (PFL / MeL)
        config     : explicit config path (instead of / overriding run_dir/configs)
        checkpoint : explicit .pt or checkpoints/ dir (instead of run_dir/checkpoints); None -> random init (DL)
    Returns (cfg, checkpoint, modality). `modalities` is filled from the model name when the config lacks it;
    data paths can be overridden with data_overrides={"slid_index_path":..., "rna": {"master_df":...}, ...}.
    """
    import yaml
    run_dir = Path(rep["run_dir"]) if rep.get("run_dir") else None
    cfg_path = rep.get("config")
    if cfg_path is None and run_dir is not None:
        cands = sorted((run_dir / "configs").glob("*_config.yaml")) or sorted((run_dir / "configs").glob("*.yaml"))
        if not cands:
            raise FileNotFoundError(f"no config in {run_dir / 'configs'}")
        cfg_path = cands[0]
    if cfg_path is None:
        raise ValueError(f"{rep.get('name')}: give 'config' or 'run_dir'")
    cfg = yaml.safe_load(open(cfg_path))
    if not cfg.get("modalities"):
        cfg["modalities"] = MODEL_MODALITIES[rep["model"]]
    if data_overrides:
        for k, v in data_overrides.items():
            if isinstance(v, dict):
                cfg["data"].setdefault(k, {}).update(v)
            elif v is not None:
                cfg["data"][k] = v
    ck = rep.get("checkpoint", "auto")
    if ck == "auto":
        ck = (run_dir / "checkpoints") if run_dir is not None else None
    return cfg, ck, modality_of(cfg)


# ----------------------------------------------------------------------------- persistence (script -> notebook)
def save_embeddings(E, path, info=None):
    """Write one representation to <path>.npz: patient meta, one array per layer, layer names, run info."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    layers = list(E["emb"])
    np.savez_compressed(path, meta=np.array(E["meta"].to_dict("records"), dtype=object),
                        layers=np.array(layers, dtype=object),
                        info=np.array([json.dumps(info or {}, default=str)], dtype=object),
                        **{f"L{i}": E["emb"][l] for i, l in enumerate(layers)})
    return path


def load_embeddings(emb_dir, names=None):
    """Load every <tag>.npz written by extract_embeddings.py -> {representation name: E}."""
    out = {}
    for f in sorted(Path(emb_dir).glob("*.npz")):
        z = np.load(f, allow_pickle=True)
        if "layers" not in z:
            continue
        info = json.loads(str(z["info"][0]))
        name = info.get("name", f.stem)
        if names and name not in names:
            continue
        layers = [str(l) for l in z["layers"]]
        out[name] = dict(meta=pd.DataFrame(list(z["meta"])), emb={l: z[f"L{i}"] for i, l in enumerate(layers)},
                         tag=f.stem, info=info)
    return out
