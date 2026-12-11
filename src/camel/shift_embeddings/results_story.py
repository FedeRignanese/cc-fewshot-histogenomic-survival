import ast
import glob
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, norm
from sklearn.model_selection import train_test_split
from lifelines import KaplanMeierFitter

# make the sibling modules (shift_metrics, shift_embeddings) and the camel package importable
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)                                                # shift_metrics, shift_embeddings
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..", "..")))    # project/src  (camel package)
import shift_metrics as sm  # noqa: E402
from shift_embeddings import to_M  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ----------------------------------------------------------------------------- constants
# source cohorts used for pretraining / meta-training (TCGA-PRAD excluded: 98 % censored)
SRC = ["TCGA-LIHC", "TCGA-OV", "TCGA-LUSC", "TCGA-CESC", "TCGA-KIRP", "TCGA-STAD", "TCGA-SARC", "TCGA-SKCM", "TCGA-COAD"]
# held-out target cohorts
TG = [ "TCGA-BRCA", "TCGA-HNSC", "TCGA-KIRC", "TCGA-LUAD", "TCGA-BLCA"]
# the 9 representations = <modality>_<strategy>; DL = random initialisation (before target training)
REPS = ["RNA_DL", "RNA_PFL", "RNA_MeL", "WSI_DL", "WSI_PFL", "WSI_MeL", "MM_DL", "MM_PFL", "MM_MeL", "MMcontr_PFL", "MMcontr_MeL", "MMcontr_DL"]
# plotting styles: strategy colours, variant colours, modality markers, target colours
SC = {"DL": "tab:blue", "PFL": "tab:orange", "MeL": "yellowgreen"}          # strategy colours
VCOL = {"DL": "tab:blue", "PFL": "tab:orange", "MeL-MIX": "yellowgreen", "MeL-BC": "tab:green"}
MK = {"RNA": "o", "WSI": "s", "MM": "D"}                                     # modality markers
TCOL = dict(zip(TG, ["#4C72B0", "#C44E52", "#8172B3", "#55A868", "#CCB974"]))
# model contrasts (a, b) tested in noise_floor: difference = C(a) - C(b)
PAIRS = [("RNA_MeL", "RNA_PFL"), ("WSI_MeL", "WSI_PFL"), ("MM_MeL", "MM_PFL"), ("RNA_PFL", "RNA_DL"), ("WSI_PFL", "WSI_DL"),
         ("MM_PFL", "MM_DL"), ("WSI_PFL", "RNA_PFL"), ("MM_PFL", "WSI_PFL"), ("MM_PFL", "RNA_PFL"), ("MM_MeL", "WSI_MeL")]
# 'primary' layer of each representation (encoder output; fused for MM) used for the across-model
# diagnostics; keys are '<rep>:<layer>' as in R['ss'].rl
PRIM = {"inputs:rna_input", "inputs:wsi_input", "RNA|DL:rna_emb", "RNA|PFL:rna_emb", "RNA|MeL:rna_emb", "WSI|DL:wsi_emb",
        "WSI|PFL:wsi_emb", "WSI|MeL:wsi_emb", "MM|DL:fused", "MM|PFL:fused", "MM|MeL:fused"}
# encoder-output layer of the unimodal models
EMB_KEY = {"RNA": "rna_emb", "WSI": "wsi_emb"}
# across-model diagnostics (§B): the trained main models (Cox-only MM, as in the main tables) and the primary layer of
# each modality (= PRIM for these models). Both layer sets ('primary', 'head_hidden') use the SAME models.
DIAG_REPS = ("RNA|PFL", "RNA|MeL", "WSI|PFL", "WSI|MeL", "MM|PFL", "MM|MeL")
PRIM_LAYER = {"RNA": "rna_emb", "WSI": "wsi_emb", "MM": "fused", "MMcontr": "fused"}
# (W&B modality, variant) -> name of the selected checkpoint run (for tables / hyper-parameter lookup)
CHECKPOINTS = {("RNA_only", "PFL"): "vague-sweep-19", ("RNA_only", "MeL-MIX"): "absurd-sweep-1", ("RNA_only", "MeL-MIX (copper-sweep-3, Exp02)"): "copper-sweep-3", 
               ("WSI_only", "PFL"): "ethereal-sweep-5", ("WSI_only", "MeL-MIX"): "summer-sweep-4", ("WSI_only", "MeL-BC"): "smart-sweep-1",
               ("MM", "PFL"): "likely-sweep-3", ("MM", "MeL-MIX"): "zany-sweep-1",
               ("MM", "PFL (contrastive)"): "glad-sweep-2", ("MM", "MeL-MIX (contrastive)"): "good-sweep-4"}
REPRES = {"RNA_PFL": ("RNA_only", "PFL"), "RNA_MeL": ("RNA_only", "MeL-MIX"),
          "WSI_PFL": ("WSI_only", "PFL"), "WSI_MeL": ("WSI_only", "MeL-MIX"),
          "MM_PFL": ("MM", "PFL"), "MM_MeL": ("MM", "MeL-MIX"),
          "MMcontr_PFL": ("MM", "PFL (contrastive)"), "MMcontr_MeL": ("MM", "MeL-MIX (contrastive)")}


FIG1_REPS = ["RNA_PFL", "RNA_MeL", "WSI_PFL", "WSI_MeL", "MM_PFL", "MM_MeL"]
FIG1_PAIRS = ["RNA_MeL − RNA_PFL", "WSI_MeL − WSI_PFL", "MM_MeL − MM_PFL", # training strategy effect (MeL vs PFL)
              "WSI_PFL − RNA_PFL", "MM_PFL − RNA_PFL", "MM_PFL − WSI_PFL", "MM"] # modality effect (MM vs WSI vs RNA)
# ----------------------------------------------------------------------------- style / labels
def set_style():
    """Matplotlib defaults shared by all figures (dpi, font sizes, no top/right spines)."""
    mpl.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "font.size": 10, "axes.titlesize": 11,
                         "axes.labelsize": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "legend.fontsize": 8, "xtick.labelsize": 9, "ytick.labelsize": 9})


def short(c):
    """
    'TCGA-BRCA' -> 'BRCA' (labels for tables and plots).

    Args:
        c : cohort name with the 'TCGA-' prefix.
    """
    return c.replace("TCGA-", "")


# ----------------------------------------------------------------------------- paths / loading
def default_paths(camel_root, out_dir=None, **overrides):
    """
    Build the dictionary of input/output paths.

    Args:
        camel_root : root of the local CAMEL project folder (the layout below is the local Mac layout).
        out_dir    : where tables/ and figures/ are written (default <root>/results/story).
        **overrides: any path that differs on another machine, e.g. on the cluster
                     default_paths(root, emb_dir=..., index=..., wandb=..., ssgsea=..., out=...).
    Returns:
        dict with keys root, emb_dir, index, ssgsea, wandb (the W&B test-export CSV read by load_wandb_perf),
        wandb_sweeps (folder of the sweep exports, only used by checkpoint_hparams), out.
    Raises:
        KeyError for a misspelled override key (lists the valid keys).
    """
    r = camel_root.rstrip("/") + "/"
    P = dict(root=r, emb_dir=r + "results/representations/embeddings",
             index=r + "project/data/full_slid_table_surv_class.csv", ssgsea=r + "project/data/ssgsea_scores.csv",
             wandb=r + "wandb_exports/wandb_export.csv",
             wandb_sweeps=r + "wandb_exports/wandb_sweeps/", out=out_dir or r + "results/story")
    unknown = set(overrides) - set(P)
    if unknown:
        raise KeyError(f"Unknown path keys {sorted(unknown)}; valid: {sorted(P)}")
    P.update(overrides)
    return P


def _check_paths(P):
    missing = [f"  {k}: {P[k]}" for k in ("emb_dir", "index", "wandb") if not os.path.exists(P[k])]
    if missing:
        raise FileNotFoundError("These paths do not exist (set them in default_paths(..., key=path)):\n" + "\n".join(missing))
    npz = sorted(os.path.basename(f) for f in glob.glob(os.path.join(P["emb_dir"], "*.npz")))
    if "inputs.npz" not in npz:
        raise FileNotFoundError(f"No inputs.npz in emb_dir={P['emb_dir']} (found {len(npz)} .npz: {npz[:10]}). "
                                "Point emb_dir to the folder written by extract_embeddings.py.")
    if not os.path.exists(P["ssgsea"]):
        warnings.warn(f"ssgsea file not found ({P['ssgsea']}): the biology section (§7, hallmark_analysis) needs it; all other sections run without it.")


def load_embeddings(emb_dir):
    """
    Read every <tag>.npz of extract_embeddings.py.

    Each file stores `layers` (layer names), arrays L0, L1, ... (one per layer, shape [n_patients, d]),
    `meta` (patient-level table: patient_id, project_id, time, event, n_slides) and `info` (run metadata).
    Files without a `layers` entry are skipped.

    Args:
        emb_dir : folder containing the <tag>.npz files written by extract_embeddings.py.
    Returns:
        {file stem: dict(meta=DataFrame, emb={layer name: array}, info=dict)}, e.g. E["WSI_PFL"]["emb"]["risk"].
    """
    out = {}
    for f in sorted(glob.glob(os.path.join(emb_dir, "*.npz"))):
        z = np.load(f, allow_pickle=True)
        if "layers" not in z.files:
            continue
        info = z["info"][0]
        info = json.loads(info) if isinstance(info, str) else dict(info)
        m = z["meta"]
        # meta may be stored as an array of dicts (records) or as a structured array
        meta = pd.DataFrame(list(m)) if isinstance(m[0], dict) else pd.DataFrame(m)
        out[os.path.splitext(os.path.basename(f))[0]] = dict(
            meta=meta, emb={str(l): z[f"L{i}"] for i, l in enumerate(z["layers"])}, info=info)
    return out


def _row_modality(r):
    """'RNA_only' / 'WSI_only' / 'MM' for one exported run, from the `modalities` column (e.g. "['wsi', 'rna']"),
    else from the experiment.name prefix (RNA_only_target_..., MM_target_...)."""
    m = r.get("modalities")
    if isinstance(m, str) and m.strip().startswith("["):
        mods = set(ast.literal_eval(m))
        return "MM" if mods >= {"rna", "wsi"} else ("RNA_only" if mods == {"rna"} else "WSI_only")
    return str(r.get("experiment.name")).split("_target")[0]


def load_wandb_perf(csv_path, adaptation_method=None):
    """
    Read ONE W&B export CSV containing the test runs of every modality, strategy and target, and return a tidy table.
    Only this file is read (no folder search, nothing merged from other exports).

    Per run: modality from the `modalities` column (else experiment.name), strategy from `learning_method`
    (direct -> DL, pretrain -> PFL, meta -> MeL-MIX, or MeL-BC for WSI runs with cohorts.cohort_sampling_mode
    'by_cohort' / tag 'by_cohort'); runs with lambda_cos > 0 get ' (contrastive)'.
    Kept rows: state 'finished', task survival, a test_metric_mean value, and a 'test' tag (excludes sweep runs).
    If the file holds the same (modality, variant, adaptation_method, target) more than once, the most recent run
    is kept; runs without a recorded adaptation method are kept (adaptation_method NaN), not dropped.

    Args:
        csv_path          : path of the W&B export CSV (e.g. 'Wandb results/Exp03test_wandb_export_<date>.csv').
        adaptation_method : keep only the runs adapted with this method (e.g. 'full'). None = every method: the table
                            then has one row per (modality, variant, adaptation_method, target), and the functions
                            that read one value per (modality, variant, target) (validate_zero_shot for the reps,
                            dl_table, plot_adaptation_gain_wandb, plot_mm, the IBS fallback of main_results_table)
                            raise instead of mixing methods (_perf_one_per_key).
    Returns:
        DataFrame, one row per (modality, variant, adaptation_method, target): zero_shot (= test_metric_base), adapted_mean
        (= test_metric_mean, mean over episodes), adapted_sd_episodes, delta = adapted_mean - zero_shot,
        ibs_base / ibs_adapted / ibs_delta (test_ibs_*), ibs_sd, checkpoint name, run name, created.
        These are W&B values: mean over the run's `reps` splits (seeds 333 + r), SLIDE-level C.
    """
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"W&B export not found: {csv_path} (pass the path of the export CSV as wandb=...)")
    d = pd.read_csv(csv_path)
    r = pd.DataFrame(dict(modality=[_row_modality(x) for _, x in d.iterrows()], strategy=d.get("learning_method"),
                          name=d.get("Name"), target=d.get("cohorts.target"), task=d.get("task"), state=d.get("State"),
                          tags=d.get("Tags"), created=d.get("Created"), 
                          adaptation_method=d.get("adaptation.method_used", d.get("adaptation.method")),
                          sampling=d.get("cohorts.cohort_sampling_mode"),
                          base=d.get("test_metric_base"), mean=d.get("test_metric_mean"), sd=d.get("test_metric_std"),
                          ibs_base=d.get("test_ibs_base"), ibs_adapted=d.get("test_ibs_mean"), ibs_delta=d.get("test_ibs_delta"),
                          ibs_sd=d.get("test_ibs_std"), lambda_cos=d.get("train.loss.lambda_cos"), reps=d.get("adaptation.reps")))
    r["tags"] = r["tags"].fillna("")
    r = r[(r.state == "finished") & ~r.tags.str.contains("classification") & (r.task.fillna("survival") == "survival")
          & r["mean"].notna() & r.tags.str.contains("test")]

    def variant(x):
        """Strategy variant label (DL / PFL / MeL-MIX / MeL-BC) of one run (row)."""
        if x.strategy == "meta":
            by_cohort = "by_cohort" in x.tags or x.sampling == "by_cohort"
            return "MeL-BC" if (x.modality == "WSI_only" and by_cohort) else "MeL-MIX"
        return {"direct": "DL", "pretrain": "PFL"}[x.strategy]

    r["variant"] = r.apply(variant, axis=1)
    r.loc[r.lambda_cos.fillna(0) > 0, "variant"] += " (contrastive)"
    r["checkpoint"] = [CHECKPOINTS.get((m, v), "random init") for m, v in zip(r.modality, r.variant)]
    r = r.sort_values("created").groupby(["modality", "variant", "adaptation_method", "target"], as_index=False,
                                         dropna=False).tail(1)          # dropna=False: keep runs without a method
    if adaptation_method is not None:
        r = r[r.adaptation_method == adaptation_method]

    r = r.rename(columns={"base": "zero_shot", "mean": "adapted_mean", "sd": "adapted_sd_episodes"})
    r["delta"] = r.adapted_mean - r.zero_shot
    r["reps"] = pd.to_numeric(r["reps"], errors="coerce").fillna(1).astype(int)
    cols = ["modality", "variant", "adaptation_method", "target", "strategy", "name", "checkpoint", "reps", "zero_shot", "adapted_mean",
            "adapted_sd_episodes", "delta", "ibs_base", "ibs_adapted", "ibs_delta", "ibs_sd", "created"]
    

    return r[cols].sort_values(["modality", "variant", "target"]).reset_index(drop=True)


def _perf_one_per_key(perf, where, keys=("modality", "variant", "target")):
    """Raise if the W&B table has several rows per (modality, variant, target), i.e. several adaptation methods:
    the caller reads ONE value per key and would otherwise mix (average or pick arbitrarily) methods."""
    dup = perf[perf.duplicated(list(keys), keep=False)]
    if len(dup):
        raise ValueError(f"{where}: the W&B table has several runs per {list(keys)} (adaptation methods "
                         f"{sorted(map(str, set(dup.adaptation_method)))}); build it with "
                         "load_wandb_perf(csv, adaptation_method=...) / load_all(P, wandb_method=...)")
    return perf


def _protocol():
    """
    Return a bare ReptileTrainer (constructor not run) to reuse its split / episode code.

    Only _split_target and _sample_target_episodes are called on it; they need nothing but the column names
    set here. Reusing the trainer's own methods guarantees the same test patients and episodes as the runs.
    """
    try:
        from camel.training.metatrainer import ReptileTrainer
    except ImportError:                                   # older checkout with the _ADAPT file names
        from camel.training.metatrainer_ADAPT import ReptileTrainer
    # __new__ skips __init__ (no data loading, no model); only the columns used by the split code are set
    tr = ReptileTrainer.__new__(ReptileTrainer)
    tr.patient_col, tr.event_col, tr.task = "patient_id", "event", "survival"
    return tr


def legacy_split(index, cohort, seed=333, test_ratio=0.2):
    """
    Target train/test patients exactly as in the training runs.

    Calls ReptileTrainer._split_target (patient-level, event-stratified sklearn train_test_split) on the index
    rows of `cohort`. Returns (set of train patient_ids, set of test patient_ids).

    Args:
        index      : slide index (D['index']); needs patient_id, project_id and event columns.
        cohort     : target cohort name, e.g. 'TCGA-BRCA'.
        seed       : split seed; 333 = experiment.seed of the training runs.
        test_ratio : fraction of the cohort's patients in the test split (0.2, as in the trainer).
    """
    tr_df, te_df = _protocol()._split_target(index[index.project_id == cohort], test_ratio, seed)
    return set(tr_df.patient_id), set(te_df.patient_id)


def trainer_protocol(index, cohort, n_reps=5, n_episodes=10, episode_size=20, rho=0.3, seed=333, test_ratio=0.2):
    """
    The trainer's evaluation protocol for one target, repetition by repetition, exactly as in
    ReptileTrainer._fixed_split_test: repetition r uses seed_r = seed + r for
        _split_target(cohort rows, test_ratio, seed_r)                              -> train / test patients
        _sample_target_episodes(train rows, n_episodes, episode_size, rho, seed_r)  -> episodes (patient ids)
    With n_reps / n_episodes equal to adaptation.reps / n_episodes of the runs (default 5 x 10), every split and
    episode is the one the runs used; the first k episodes of a repetition do not depend on n_episodes.

    Args:
        index        : slide index (D['index']).
        cohort       : target cohort name, e.g. 'TCGA-BRCA'.
        n_reps       : number of repetitions (Monte-Carlo splits).
        n_episodes   : episodes per repetition (adaptation.protocol_params.fixed_split.n_episodes).
        episode_size : patients per episode (episode_size).
        rho          : share of patients with an event in an episode (uncensored_ratio).
        seed         : experiment.seed of the runs (333).
        test_ratio   : fraction of patients in the test split (0.2).
    Returns:
        [(train_ids set, test_ids set, [episode patient-id list, ...]), ...], one tuple per repetition.
    """
    tr = _protocol()
    rows = index[index.project_id == cohort]
    out = []
    for r in range(n_reps):
        tr_df, te_df = tr._split_target(rows, test_ratio, seed + r)
        eps = tr._sample_target_episodes(tr_df, n_episodes, episode_size, rho, seed + r)
        out.append((set(tr_df.patient_id), set(te_df.patient_id), [list(ep) for ep in eps]))
    return out


def load_all(P, seed=333, n_reps=5, n_episodes=10, episode_size=20, rho=0.3, wandb_method=None):
    """
    Load everything the analysis needs into one dictionary D (passed to every other function).

    Steps: check paths, read the embeddings (asserting that every file has the same patient order as
    inputs.npz), read the slide index, compute the seed-`seed` train/test split of each target, read ssGSEA
    (optional) and the W&B performance table, create <out>/tables and <out>/figures.

    Args:
        P    : paths dictionary from default_paths.
        seed         : experiment.seed of the runs (333); repetition r uses seed + r.
        n_reps       : adaptation.reps of the runs (number of train/test splits per target).
        n_episodes   : adaptation.protocol_params.fixed_split.n_episodes (episodes per repetition).
        episode_size : patients per episode; rho: share of patients with an event in an episode.
    Returns:
        D = dict(E=embeddings, meta=patient table (row order of all arrays), index=slide index,
                 splits={target: (train ids, test ids)} (seed-333 split of the runs),
             protocol={target: trainer_protocol(...)} (n_reps splits x n_episodes episodes, trainer code),
             design=dict(n_reps, n_episodes, episode_size, rho, seed),
             perf=load_wandb_perf(...), ssgsea=DataFrame|None, P=paths).
    """
    _check_paths(P)
    E = load_embeddings(P["emb_dir"])
    if "inputs" not in E:
        raise ValueError(f"inputs.npz in {P['emb_dir']} has no 'layers' entry (not written by extract_embeddings.py?)")
    meta = E["inputs"]["meta"]
    for k, v in E.items():
        # every representation must share the row order of inputs.npz (arrays are indexed by the same masks)
        assert (v["meta"].patient_id.values == meta.patient_id.values).all(), f"patient order differs in {k}"
    index = pd.read_csv(P["index"], index_col=0)
    # the trainer's own protocol (n_reps splits x n_episodes episodes); repetition 0 = seed-333 split
    protocol = {t: trainer_protocol(index, t, n_reps=n_reps, n_episodes=n_episodes, episode_size=episode_size, rho=rho, seed=seed)
                for t in TG}
    splits = {t: protocol[t][0][:2] for t in TG}
    gs = pd.read_csv(P["ssgsea"]) if os.path.exists(P["ssgsea"]) else None
    os.makedirs(os.path.join(P["out"], "figures"), exist_ok=True)
    os.makedirs(os.path.join(P["out"], "tables"), exist_ok=True)
    return dict(E=E, meta=meta, index=index, splits=splits, protocol=protocol,
                design=dict(n_reps=n_reps, n_episodes=n_episodes, episode_size=episode_size, rho=rho, seed=seed), perf=load_wandb_perf(P["wandb"], adaptation_method=wandb_method), ssgsea=gs, P=P)


def save(D, obj, name):
    """
    Save a matplotlib Figure as <out>/figures/<name>.pdf or a DataFrame as <out>/tables/<name>.csv.
    The index is written only if it is not a plain RangeIndex. Returns the file path.

    Args:
        D    : analysis dictionary from load_all (only D['P']['out'] is used).
        obj  : matplotlib Figure (-> .pdf) or pandas DataFrame (-> .csv).
        name : file name; the extension is added if missing.
    """
    if isinstance(obj, plt.Figure):
        path = os.path.join(D["P"]["out"], "figures", name if name.endswith(".pdf") else name + ".pdf")
        obj.savefig(path, bbox_inches="tight")
    else:
        path = os.path.join(D["P"]["out"], "tables", name if name.endswith(".csv") else name + ".csv")
        obj.to_csv(path, index=not isinstance(obj.index, pd.RangeIndex))
    return path


# ----------------------------------------------------------------------------- survival metrics
def harrell(t, e, r):
    """
    Harrell's concordance index (patient level).

    C = P(r_i > r_j | t_i < t_j, patient i had an event); ties in risk count 1/2. 0.5 = random ranking.
    Computed with torchsurv's ConcordanceIndex through shift_metrics.harrell_c — the same library call as the
    trainer (_eval_surv_model), so every C-index in the analysis and in W&B comes from one implementation.
    torchsurv counts (i, j) as comparable if i had an event and t_j > t_i, or t_j == t_i with j censored.

    Args:
        t : survival / follow-up times.
        e : event indicators (1 = event, 0 = censored).
        r : risk scores (higher = worse prognosis).
    """
    return sm.harrell_c(t, e, r)


def stratified_c(T, E, R, G):
    """
    Within-group (stratified) C-index on a pool of several cohorts.

    Only pairs of patients from the SAME group (cohort) are compared:
        C_strat = sum_g (concordant_g + 0.5 tied_g) / sum_g (concordant_g + discordant_g + tied_g),
    i.e. a pair-count-weighted mean of within-cohort C. Unlike the pooled C it gives no credit for merely
    recognising which cohort a patient comes from. Pair counts come from torchsurv's ConcordanceIndex.

    Args:
        T : survival times.
        E : event indicators (1 = event).
        R : risk scores (higher = worse).
        G : group (cohort) label of each patient; pairs are formed only within a group.
    """
    import torch
    from torchsurv.metrics.cindex import ConcordanceIndex
    num = den = 0.0
    for g in np.unique(G):
        k = G == g
        ci = ConcordanceIndex()
        ci(torch.as_tensor(R[k], dtype=torch.float64), torch.as_tensor(E[k].astype(bool)), torch.as_tensor(T[k], dtype=torch.float64))
        c, d, tie = (float(torch.as_tensor(x).sum()) for x in (ci.concordant, ci.discordant, ci.tied_risk))
        # accumulate pair counts over groups: pairs ACROSS groups are never formed
        num += c + 0.5 * tie; den += c + d + tie
    return num / den


def risk(D, rep, mask):
    """
    Zero-shot risk scores of representation `rep` (e.g. 'MM_PFL') for the patients selected by boolean `mask`.

    Args:
        D    : analysis dictionary returned by load_all (E embeddings, meta patient table, index, splits, perf, ssgsea, P paths).
        rep  : representation name, a key of D['E'] (e.g. 'MM_PFL').
        mask : boolean array over the rows of D['meta'] selecting the patients.
    """
    return D["E"][rep]["emb"]["risk"][mask, 0]


def test_mask(D, t):
    """
    Boolean mask (over D['meta'] rows) of the seed-333 TEST patients of target `t`.

    Args:
        D : analysis dictionary returned by load_all (E embeddings, meta patient table, index, splits, perf, ssgsea, P paths).
        t : target cohort name, e.g. 'TCGA-BRCA'.
    """
    return D["meta"].patient_id.isin(D["splits"][t][1]).values


def cohort_mask(D, t):
    """
    Boolean mask (over D['meta'] rows) of ALL patients of cohort `t`.

    Args:
        D : analysis dictionary returned by load_all (E embeddings, meta patient table, index, splits, perf, ssgsea, P paths).
        t : cohort name (source or target), e.g. 'TCGA-LUSC'.
    """
    return (D["meta"].project_id == t).values


# ============================================================================= 1. cohorts + noise floor
def cohort_table(D):
    """
    Section 1.1 — descriptive table of every cohort (patient level).

    Columns: role (source/target/excluded), n_patients, n_slides, slides_per_pt, pct_multi_slide, events,
    pct_censored, median_fu_days (REVERSE Kaplan-Meier: KM of the censoring times, the standard estimator of
    potential follow-up), median_os_days (KM median), os_5y (KM survival at 5 years), median_time_events.

    Args:
        D : analysis dictionary returned by load_all (E embeddings, meta patient table, index, splits, perf, ssgsea, P paths).
    Returns:
        (cohort table, patient table [patient_id, project_id, time, event, n_slides]).
    """
    idx = D["index"]
    pat = idx.drop_duplicates("patient_id")[["patient_id", "project_id", "time", "event"]].merge(
        idx.groupby("patient_id").slide_id.nunique().rename("n_slides").reset_index(), on="patient_id")
    rows = []
    for co, g in pat.groupby("project_id"):
        rows.append(dict(cohort=co, role="target" if co in TG else "source" if co in SRC else "excluded",
                         n_patients=len(g), n_slides=int(g.n_slides.sum()), slides_per_pt=g.n_slides.mean(),
                         pct_multi_slide=100 * (g.n_slides > 1).mean(), events=int(g.event.sum()),
                         pct_censored=100 * (1 - g.event.mean()),
                         # reverse KM: censoring treated as the event -> median potential follow-up
                         median_fu_days=KaplanMeierFitter().fit(g.time, 1 - g.event).median_survival_time_,   # reverse KM
                         median_os_days=KaplanMeierFitter().fit(g.time, g.event).median_survival_time_,
                         os_5y=float(KaplanMeierFitter().fit(g.time, g.event).survival_function_at_times(5 * 365.25).iloc[0]),
                         median_time_events=g.time[g.event == 1].median()))
    return pd.DataFrame(rows).sort_values(["role", "cohort"]).reset_index(drop=True), pat


def noise_floor(D, B=1000, B_full=500, seed=0):
    """
    Section 1.2-1.4 — how large a C-index or a C-index difference must be to be distinguishable from noise.

    Per target and representation (zero-shot risk, patient level):
        C_patient            C on the seed-333 test split
        boot_se, ci_lo/hi    B nonparametric bootstrap resamples of the test patients: SD and 95 % percentile CI
        null_sd, null_q975   B random permutations of the risk (a model with no information): the chance band is
                             [1 - null_q975, null_q975]
        C_full_cohort        C on all target patients (valid for zero-shot models: no target label was used)

    Paired contrasts for every (a, b) in PAIRS:
        dC_test, se_test, p_test   difference on the test split; SE from the PAIRED bootstrap (the same resampled
                                   patients for a and b, so their correlated errors cancel); two-sided bootstrap p
        dC_full, se_full, p_full   the same on the whole cohort (B_full paired resamples)
        MDD_test / MDD_full        minimum detectable difference = 2.8 x SE (alpha 0.05 two-sided, power 80 %)
        spearman_risk              rank correlation of the two models' risks (high -> small paired SE)

    Pooled over the 5 targets (equal weights, independent targets):
        mean_dC_full, se = sqrt(sum se_t^2) / 5, z, two-sided normal p, p_holm (Holm-adjusted over the
    PAIRS family), n_pos (targets with dC > 0).

    Args:
        D          : analysis dictionary returned by load_all (E embeddings, meta patient table, index, splits, perf, ssgsea, P paths).
        B          : number of bootstrap resamples and of risk permutations on each test split.
        B_full     : number of paired bootstrap resamples of the whole cohort (whole-cohort contrasts).
        seed       : seed of the generator used for the bootstraps and permutations.
    Returns:
        nf (per target x representation), pr (paired contrasts), pool (pooled contrasts),
        boot ({target: {rep: bootstrap C array}}, reused by later plots).
    """
    rng = np.random.default_rng(seed)
    meta = D["meta"]
    nf, boot = [], {}
    Ra = {}                              # per target: whole-cohort risks
    for t in TG:
        m = test_mask(D, t)
        T, E = meta.time[m].values, meta.event[m].values; n = m.sum()
        R = {k: risk(D, k, m) for k in REPS}
        # one set of bootstrap indices shared by ALL representations -> paired comparisons below
        bidx = rng.integers(0, n, (B, n))
        boot[t] = {k: np.array([harrell(T[b], E[b], R[k][b]) for b in bidx]) for k in REPS}
        # permutation null: random ranks = a model with no information about survival
        null = np.array([harrell(T, E, rng.permutation(n)) for _ in range(B)])
        allm = cohort_mask(D, t); Ta, Ea = meta.time[allm].values, meta.event[allm].values
        Ra[t] = {k: risk(D, k, allm) for k in REPS}                  # whole-cohort risks, computed once
        for k in REPS:
            nf.append(dict(target=t, rep=k, n_test=int(n), events_test=int(E.sum()), C_patient=harrell(T, E, R[k]),
                           boot_se=boot[t][k].std(ddof=1), ci_lo=np.percentile(boot[t][k], 2.5),
                           ci_hi=np.percentile(boot[t][k], 97.5), null_sd=null.std(ddof=1),
                           null_q975=np.percentile(null, 97.5), C_full_cohort=harrell(Ta, Ea, Ra[t][k])))
    nf = pd.DataFrame(nf)

    pr = []
    for t in TG:
        m = test_mask(D, t); allm = cohort_mask(D, t)
        Tt, Et = meta.time[m].values, meta.event[m].values
        Ta, Ea = meta.time[allm].values, meta.event[allm].values; na = allm.sum()
        bfull = rng.integers(0, na, (B_full, na))
        # whole-cohort bootstrap C of every model in PAIRS, on the SAME resamples (computed once per model,
        # then differenced per pair: identical values to computing each pair separately, fewer C-index calls)
        used = sorted({k for pair in PAIRS for k in pair})
        c_boot = {k: np.array([harrell(Ta[i], Ea[i], Ra[t][k][i]) for i in bfull]) for k in used}
        c_whole = {k: harrell(Ta, Ea, Ra[t][k]) for k in used}
        for a, b in PAIRS:
            # paired bootstrap difference on the test split (same resampled patients for a and b)
            d_test = boot[t][a] - boot[t][b]
            d_full = c_boot[a] - c_boot[b]
            full = c_whole[a] - c_whole[b]
            pr.append(dict(target=t, a=a, b=b, pair=f"{a} − {b}",
                           spearman_risk=spearmanr(risk(D, a, m), risk(D, b, m))[0],
                           dC_test=harrell(Tt, Et, risk(D, a, m)) - harrell(Tt, Et, risk(D, b, m)),
                           se_test=d_test.std(ddof=1), p_test=2 * min((d_test <= 0).mean(), (d_test >= 0).mean()),
                           dC_full=full, se_full=d_full.std(ddof=1),
                           p_full=2 * min((d_full <= 0).mean(), (d_full >= 0).mean())))
    pr = pd.DataFrame(pr)
    # minimum detectable difference: (z_0.975 + z_0.80) * SE = 2.8 * SE
    pr["MDD_test"], pr["MDD_full"] = 2.8 * pr.se_test, 2.8 * pr.se_full
    # fixed-effect pooling over targets with equal weights: SE = sqrt(sum SE_t^2) / n_targets
    pool = pr.groupby("pair").apply(lambda g: pd.Series(dict(
        mean_dC_full=g.dC_full.mean(), se=np.sqrt((g.se_full ** 2).sum()) / len(g), n_pos=int((g.dC_full > 0).sum()))),
        include_groups=False).reset_index()
    pool["z"] = pool.mean_dC_full / pool.se
    pool["p"] = 2 * norm.sf(pool.z.abs())
    # Holm step-down adjustment over the pooled contrasts (family-wise error rate over the PAIRS family)
    from statsmodels.stats.multitest import multipletests
    pool["p_holm"] = multipletests(pool.p, method="holm")[1]
    return nf, pr, pool, boot


def load_noise_floor(D, recompute=False, B=1000, B_full=500, seed=0):
    """
    noise_floor() computed once and then read: the outputs nf, pr, pool are saved with their settings in
    <out>/tables/noise_floor_cache.pkl (and as noise_floor.csv, paired_contrasts_zero_shot.csv,
    pooled_contrasts_zero_shot.csv). Later calls with the same B, B_full and seed load the file instead of repeating
    the bootstrap. Pass recompute=True after re-extracting the embeddings or changing the splits.

    Args:
        D         : analysis dictionary from load_all.
        recompute : compute even if a cache with the same settings exists.
        B, B_full, seed : as noise_floor.
    Returns:
        nf, pr, pool (as noise_floor, without the per-resample arrays).
    """
    f = os.path.join(D["P"]["out"], "tables", "noise_floor_cache.pkl")
    settings = dict(B=B, B_full=B_full, seed=seed)
    if not recompute and os.path.exists(f):
        c = pd.read_pickle(f)
        if c.get("settings") == settings:
            return c["nf"], c["pr"], c["pool"]
        warnings.warn(f"{f} was made with {c.get('settings')}, not {settings}; recomputing")
    nf, pr, pool, _ = noise_floor(D, B=B, B_full=B_full, seed=seed)
    pd.to_pickle(dict(settings=settings, nf=nf, pr=pr, pool=pool), f)
    save(D, nf, "noise_floor"); save(D, pr, "paired_contrasts_zero_shot"); save(D, pool, "pooled_contrasts_zero_shot")
    return nf, pr, pool


def validate_zero_shot(D):
    """
    Section 1.5 — check the extracted risks against the zero-shot C logged in W&B.

    For PFL / MeL x RNA, WSI, MM and every target, the W&B test_metric_base is compared with the C recomputed
    from the checkpoint risk on the same test patients, (i) per patient and (ii) per slide (each patient repeated
    n_slides times, as the trainer's slide-level dataset does). W&B test_metric_base is the MEAN over the run's
    adaptation.reps repetitions, so both recomputed values are averaged over the same repetitions (the first
    `reps` splits of D['protocol']). An exact slide-level match confirms embeddings, checkpoints and splits.

    Args:
        D : analysis dictionary from load_all (uses meta, protocol, the risk layers and perf).
    Returns: DataFrame [rep, target, reps, wandb, patient, slide].
    """
    meta, perf = D["meta"], D["perf"]
    rows = []
    for rep, (mod, var) in REPRES.items():
        for t in TG:
            sub = perf[(perf.modality == mod) & (perf.variant == var) & (perf.target == t)]
            if sub.zero_shot.round(6).nunique() > 1 or sub.reps.nunique() > 1:      # same checkpoint for every method
                raise ValueError(f"validate_zero_shot: {rep} / {t}: W&B runs with different zero-shot C or reps:\n"
                                 + sub[["adaptation_method", "name", "zero_shot", "reps"]].to_string(index=False))
            n_r = int(sub.reps.iloc[0]) if len(sub) else len(D["protocol"][t])
            if n_r > len(D["protocol"][t]):
                raise ValueError(f"run used {n_r} repetitions but load_all(n_reps={len(D['protocol'][t])})")
            pat, sld = [], []
            for _, te_ids, _ in D["protocol"][t][:n_r]:
                m = meta.patient_id.isin(te_ids).values; n_ = meta.n_slides[m].values.astype(int)
                pat.append(harrell(meta.time[m], meta.event[m], risk(D, rep, m)))
                # slide-level C: repeat each patient n_slides times, as the trainer's slide dataset does
                sld.append(harrell(np.repeat(meta.time[m].values, n_), np.repeat(meta.event[m].values, n_), np.repeat(risk(D, rep, m), n_)))
            rows.append(dict(rep=rep, target=short(t), reps=n_r, wandb=sub.zero_shot.iloc[0] if len(sub) else np.nan,
                             patient=float(np.mean(pat)), slide=float(np.mean(sld))))
    return pd.DataFrame(rows)





def fig1_table(tab, level="patient", adaptation_method=None, reps=FIG1_REPS, **filters):
    """
    Rows of adaptation_delta_ci used by plot_noise_floor: one run per (target, rep) at `level`.

    Args:
        tab               : output of adaptation_delta_ci (needs the rep column, from run_labels or label_fn).
        level             : 'patient' (mean risk per patient) or 'slide' (trainer / W&B metric).
        adaptation_method : keep only runs with this adaptation method (the adapted C depends on it; c_base does not).
        reps              : representations to keep (REPS naming).
        **filters         : extra equality filters on tab columns, e.g. contrastive=False, variant="MeL-MIX".
    Returns:
        DataFrame indexed by (cohort, rep). Raises ValueError if a (target, rep) still has several runs.
    """
    t = tab[(tab.level == level) & tab.rep.isin(reps) & tab.cohort.isin(TG)]
    if adaptation_method is not None:
        t = t[t.adaptation_method == adaptation_method]
    for col, val in filters.items():
        t = t[t[col] == val]
    dup = t.groupby(["cohort", "rep"]).size()
    if (dup > 1).any():
        raise ValueError("several runs per (target, rep); filter with adaptation_method= / variant= / contrastive=:\n"
                         + t[t.set_index(["cohort", "rep"]).index.isin(dup[dup > 1].index)][
                             ["cohort", "rep", "variant", "adaptation_method", "run"]].to_string(index=False))
    missing = sorted(set((c, r) for c in TG for r in reps) - set(zip(t.cohort, t.rep)))
    if missing:
        warnings.warn(f"no run for {len(missing)} (target, rep): {missing}")
    return t.set_index(["cohort", "rep"])


def paired_contrasts(tab, pairs=FIG1_PAIRS, level="patient", contrast="base", n_boot=1000, alpha=0.05, seed=0,
                     adaptation_method=None, load_only=False, metric="c", episodes="fixed", **filters):
    """
    Paired bootstrap contrasts between representations, per target and pooled over targets, from the trainer's
    test predictions (Figure 1B).

    For each target and pair 'a − b' (e.g. 'MM_PFL − WSI_PFL'), the two runs' test_predictions.pkl are loaded and the
    C-index of both models is bootstrapped with the SAME resampled test patients (paired_bootstrap.bootstrap_c with a
    common seed; one shared multinomial draw over the union of the splits' test patients), so the noise the two
    models share (which patients are in the test set) cancels. Δ = C_a − C_b is averaged over the splits. The pair
    is skipped (paired=False) if the two runs were not evaluated on identical test rows. A model's bootstrap is READ
    from its run's results/bootstrap_replicates_B<n_boot>_seed<seed>.npz when present and matching (identical to
    recomputing it), otherwise computed; columns from_replicates_a / _b record which.

    Args:
        tab               : output of adaptation_delta_ci (one row per run x level; needs rep and pred_path).
        pairs             : contrasts 'a − b' with a, b in the rep naming.
        level             : 'patient' or 'slide'.
        contrast          : 'base' = zero-shot models; 'adapted' = after adaptation, mean over episodes;
                            'gain' = adaptation gain (adapted − zero-shot) of a minus that of b.
        metric            : 'c' (C-index; Δ > 0 = a better) or 'ibs' (integrated Brier score on the same resamples;
                            Δ < 0 = a better). The IBS needs predictions with the episodes' calibration rows; pairs
                            whose runs have none are skipped (reason 'no IBS').
        episodes          : 'fixed' (mean over the runs' own episodes) or 'resampled' (episodes also drawn with
                            replacement on every resample, the same draw for a and b: the interval of the expected
                            value over random 20-patient episodes, as ci_pe; see paired_bootstrap.model_from_replicates).
        n_boot, alpha, seed : bootstrap settings (seed shared by all models -> paired resamples).
        load_only         : True -> never run the bootstrap: a model without a matching replicate file is not computed,
                            and its pairs are skipped (reason 'no replicate file').
        adaptation_method, **filters : run selection, see fig1_table (needed for contrast='adapted').
    Returns:
        contr : one row per (target, pair): c_a, c_b (the metric of a and b), delta, ci_lo, ci_hi, se, p, delta_per_rep, paired,
                from_replicates_a / from_replicates_b (bootstrap read from disk rather than computed), and reason
                for skipped pairs ('different test rows' or 'no replicate file').
        pool  : one row per pair: mean_delta (equal weights over targets), se = sqrt(sum se_t^2) / n_targets, z,
                two-sided normal p, p_holm (Holm over the pairs), n_pos (targets with Δ > 0), n_targets.
    """
    from camel.training.paired_bootstrap import (bootstrap_c, contrast as _contrast, draw_replicates, has_calibration,
                                                  model_from_replicates)
    from statsmodels.stats.multitest import multipletests
    if metric not in ("c", "ibs") or contrast not in ("base", "adapted", "gain"):
        raise ValueError("metric must be 'c' or 'ibs'; contrast 'base', 'adapted' or 'gain'")

    def _model(pf):
        """(bootstrap of one run's model in the bootstrap_c format, read from replicates?) or (None, reason)."""
        preds = pd.read_pickle(pf)
        if metric == "ibs" and not has_calibration(preds):
            return None, "no IBS"
        raw = _stored_replicates(pf, preds, n_boot, seed, (level,))
        if raw is not None:
            return model_from_replicates(raw, level, contrast, metric, episodes), True
        if load_only:
            return None, "no replicate file"
        if metric == "c" and contrast != "gain" and episodes == "fixed":   # one model only: cheaper than draw_replicates
            return bootstrap_c(preds, which=contrast, n_boot=n_boot, seed=seed, levels=(level,))[level], False
        raw = draw_replicates(preds, n_boot=n_boot, seed=seed, levels=(level,))
        return model_from_replicates(raw, level, contrast, metric, episodes), False
    reps_needed = sorted({x for p in pairs for x in p.split(" − ")})
    g = fig1_table(tab, level=level, adaptation_method=adaptation_method, reps=reps_needed, **filters)
    rows = []
    for t in TG:
        cache = {}
        for p in pairs:
            a, b = p.split(" − ")
            if (t, a) not in g.index or (t, b) not in g.index:
                continue
            for k in (a, b):
                if k not in cache:
                    cache[k] = _model(g.loc[(t, k), "pred_path"])
            if cache[a][0] is None or cache[b][0] is None:
                why = cache[a][1] if cache[a][0] is None else cache[b][1]
                rows.append(dict(target=t, pair=p, a=a, b=b, paired=False, reason=why)); continue
            try:
                d = _contrast(cache[a][0], cache[b][0], alpha=alpha)
            except ValueError:
                rows.append(dict(target=t, pair=p, a=a, b=b, paired=False, reason="different test rows")); continue
            rows.append(dict(target=t, pair=p, a=a, b=b, paired=True, c_a=d["c_a"], c_b=d["c_b"], delta=d["delta"],
                             ci_lo=d["ci"][0], ci_hi=d["ci"][1], se=d["se"], p=d["p"],
                             delta_per_rep=np.round(d["delta_rep"], 4).tolist(),
                             from_replicates_a=cache[a][1], from_replicates_b=cache[b][1]))
    contr = pd.DataFrame(rows)
    if contr.empty:   # no pair has runs for both models (e.g. adaptation_method='meta' with a PFL model): empty result
        warnings.warn(f"paired_contrasts: no pair of {list(pairs)} has runs for both models "
                      f"(adaptation_method={adaptation_method!r}, level={level!r}, filters={filters})")
        contr = pd.DataFrame(columns=["target", "pair", "a", "b", "paired", "reason"]).astype({"paired": bool})
    contr.attrs["contrast"], contr.attrs["metric"], contr.attrs["episodes"] = contrast, metric, episodes
    if "reason" not in contr:
        contr["reason"] = None
    if (~contr.paired).any():
        warnings.warn("skipped pairs:\n" + contr[~contr.paired][["target", "pair", "reason"]].to_string(index=False))
    ok = contr[contr.paired]
    if ok.empty:
        return contr, pd.DataFrame(columns=["pair", "mean_delta", "se", "n_pos", "n_targets", "z", "p", "p_holm"])
    pool = ok.groupby("pair").apply(lambda x: pd.Series(dict(
        mean_delta=x.delta.mean(), se=np.sqrt((x.se ** 2).sum()) / len(x), n_pos=int((x.delta > 0).sum()),
        n_targets=len(x))), include_groups=False).reset_index()
    pool["z"] = pool.mean_delta / pool.se
    pool["p"] = 2 * norm.sf(pool.z.abs())
    pool["p_holm"] = multipletests(pool.p, method="holm")[1]
    return contr, pool


def _has_se(d, se):
    """True if column `se` exists and is finite for every row of d (pooling needs one SE per target)."""
    return se in d and len(d) > 0 and bool(np.isfinite(d[se].to_numpy(dtype=float)).all())


def add_pe_p(dt, alpha=0.05, holm=True):
    """
    p-values that match the episodes-resampled intervals of a delta_table / method_contrasts output.
    dC_p / dIBS_p come from the episodes-FIXED bootstrap. Pooled rows carry a normal pe interval
    (mean ± z SE_pe), so SE_pe = (pe_hi − pe_lo) / (2 z) and p_pe = 2 Φ(−|Δ| / SE_pe); per-target rows (percentile
    intervals) get NaN. With holm=True also dC_p_pe_holm / dIBS_p_pe_holm, Holm over the pooled rows of `dt`
    (one family per call).
    """
    from statsmodels.stats.multitest import multipletests
    z, out = norm.ppf(1 - alpha / 2), dt.copy()
    pooled = out.target == "pooled"
    for pre in ("dC", "dIBS"):
        se = (out[f"{pre}_pe_hi"] - out[f"{pre}_pe_lo"]) / (2 * z)
        out[f"{pre}_p_pe"] = np.where(pooled & (se > 0), 2 * norm.sf((out[pre] / se).abs()), np.nan)
        if holm:
            out[f"{pre}_p_pe_holm"] = np.nan
            ok = pooled & out[f"{pre}_p_pe"].notna()
            if ok.any():
                out.loc[ok, f"{pre}_p_pe_holm"] = multipletests(out.loc[ok, f"{pre}_p_pe"], method="holm")[1]
    return out


def _pool_rows(d, delta, se, alpha=0.05):
    """Equal-weight pooling over targets of per-target Δ with bootstrap SE (as paired_contrasts):
    mean, SE = sqrt(sum SE_t^2) / n_targets, normal CI and two-sided p."""
    z = norm.ppf(1 - alpha / 2)
    m, sd = d[delta].mean(), np.sqrt((d[se] ** 2).sum()) / len(d)
    return m, m - z * sd, m + z * sd, 2 * norm.sf(abs(m / sd)) if sd > 0 else np.nan


DELTA_COLS = ["comparison", "target", "dC", "dC_lo", "dC_hi", "dC_pe_lo", "dC_pe_hi", "dC_p",
              "dIBS", "dIBS_lo", "dIBS_hi", "dIBS_pe_lo", "dIBS_pe_hi", "dIBS_p", "n_targets", "n_targets_ibs"]


def delta_table(tab, kind="adaptation", pairs=FIG1_PAIRS, contrast="base", level="patient", adaptation_method=None,
                reps=FIG1_REPS, n_boot=1000, seed=0, alpha=0.05, load_only=False, pooled_only=False, **filters):
    """
    ΔC-index and ΔIBS with 95 % bootstrap CIs side by side, from the trainer's predictions (same patient resamples
    for both metrics). One row per (comparison, target) and one row per comparison pooled over the targets.
    Two intervals for every Δ:
        *_lo / *_hi        episodes fixed: test patients resampled, the runs' own 10 episodes per split kept
                           (uncertainty of the result for THIS set of episodes);
        *_pe_lo / *_pe_hi  episodes resampled too: on every resample the episodes are drawn with replacement
                           (uncertainty of the expected result for a random 20-patient episode; usually wider, since it adds the
                           episode-to-episode spread, but with finite B a percentile interval can come out slightly narrower).

        kind='adaptation' : comparison '<rep>: adapted − zero-shot' for every rep in `reps`, read from `tab`
                            (adaptation_delta_ci): ΔC = delta [ci_lo, ci_hi] [ci_pe_lo, ci_pe_hi], ΔIBS = ibs_delta
                            [ibs_ci_lo, ibs_ci_hi] [ibs_ci_pe_lo, ibs_ci_pe_hi];
        kind='models'     : comparison 'a − b' for every pair, paired_contrasts with metric 'c' / 'ibs' and
                            episodes 'fixed' / 'resampled' (the same episode draw for a and b), with `contrast` =
                            'base' (zero-shot models; the zero-shot C does not depend on the episodes, so its two
                            intervals coincide), 'adapted' or 'gain' (difference of adaptation gains).
    Per-target CIs are bootstrap percentile intervals; pooled rows use the equal-weight mean over targets with
    SE = sqrt(sum SE_t^2) / n_targets (SE of the matching interval) and a normal interval (as paired_contrasts).
    Δ > 0 is better for the C-index, Δ < 0 is better for the IBS. ΔIBS is NaN for runs whose predictions have no
    episode calibration rows.

    Args:
        tab        : output of adaptation_delta_ci.
        kind       : 'adaptation' or 'models'.
        pairs      : contrasts 'a − b' (kind='models').
        contrast   : 'base' | 'adapted' | 'gain' (kind='models').
        level      : 'patient' or 'slide'.
        adaptation_method, reps, **filters : run selection, see fig1_table.
        n_boot, seed, alpha, load_only     : bootstrap settings (must match the replicate files), see paired_contrasts.
        pooled_only: keep only the pooled rows.
    Returns: DataFrame DELTA_COLS = [comparison, target, dC, dC_lo, dC_hi, dC_pe_lo, dC_pe_hi, dC_p, dIBS, dIBS_lo,
             dIBS_hi, dIBS_pe_lo, dIBS_pe_hi, dIBS_p, n_targets, n_targets_ibs] (p from the episodes-fixed bootstrap;
             n_targets* = targets entering each pooled row, fewer for the IBS if some runs have no calibration rows);
             format it with format_delta_table.
    """
    rows = []
    if kind == "adaptation":
        g = fig1_table(tab, level=level, adaptation_method=adaptation_method, reps=reps, **filters).reset_index()
        for k in reps:
            d = g[g.rep == k]
            if d.empty:
                continue
            name = f"{k.replace('_', ' ')}: adapted − zero-shot"
            for _, r in d.iterrows():
                rows.append(dict(comparison=name, target=short(r.cohort), dC=r.delta, dC_lo=r.ci_lo, dC_hi=r.ci_hi,
                                 dC_pe_lo=r.ci_pe_lo, dC_pe_hi=r.ci_pe_hi, dC_p=r.p,
                                 dIBS=r.ibs_delta, dIBS_lo=r.ibs_ci_lo, dIBS_hi=r.ibs_ci_hi,
                                 dIBS_pe_lo=r.ibs_ci_pe_lo, dIBS_pe_hi=r.ibs_ci_pe_hi, dIBS_p=r.ibs_p,
                                 n_targets=1, n_targets_ibs=int(pd.notna(r.ibs_delta))))
            di = d.dropna(subset=["ibs_se"])
            pool = lambda dd, col, se: _pool_rows(dd.dropna(subset=[se]), col, se, alpha) if dd[se].notna().any() else (np.nan,) * 4
            pc, pc_pe = pool(d, "delta", "se"), pool(d, "delta", "se_pe")
            pi, pi_pe = pool(di, "ibs_delta", "ibs_se"), pool(di, "ibs_delta", "ibs_se_pe")
            rows.append(dict(comparison=name, target="pooled", dC=pc[0], dC_lo=pc[1], dC_hi=pc[2],
                             dC_pe_lo=pc_pe[1], dC_pe_hi=pc_pe[2], dC_p=pc[3],
                             dIBS=pi[0], dIBS_lo=pi[1], dIBS_hi=pi[2], dIBS_pe_lo=pi_pe[1], dIBS_pe_hi=pi_pe[2], dIBS_p=pi[3],
                             n_targets=len(d), n_targets_ibs=len(di)))
    elif kind == "models":
        kw = dict(pairs=pairs, level=level, contrast=contrast, n_boot=n_boot, alpha=alpha, seed=seed,
                  adaptation_method=adaptation_method, load_only=load_only, **filters)
        res = {(m, e): paired_contrasts(tab, metric=m, episodes=e, **kw) for m in ("c", "ibs") for e in ("fixed", "resampled")}
        z = norm.ppf(1 - alpha / 2)
        for p in pairs:
            per = {key: r[0][(r[0].pair == p) & r[0].paired].set_index("target") for key, r in res.items()}
            for t in TG:
                row = dict(comparison=p.replace("_", " "), target=short(t))
                for m, pre in (("c", "dC"), ("ibs", "dIBS")):
                    fx, rs_ = per[(m, "fixed")], per[(m, "resampled")]
                    ok = t in fx.index
                    row.update({pre: fx.loc[t, "delta"] if ok else np.nan, f"{pre}_lo": fx.loc[t, "ci_lo"] if ok else np.nan,
                                f"{pre}_hi": fx.loc[t, "ci_hi"] if ok else np.nan, f"{pre}_p": fx.loc[t, "p"] if ok else np.nan,
                                f"{pre}_pe_lo": rs_.loc[t, "ci_lo"] if t in rs_.index else np.nan,
                                f"{pre}_pe_hi": rs_.loc[t, "ci_hi"] if t in rs_.index else np.nan})
                    row["n_targets" if m == "c" else "n_targets_ibs"] = int(ok)
                if row["n_targets"] or row["n_targets_ibs"]:
                    rows.append(row)
            pooled = dict(comparison=p.replace("_", " "), target="pooled")
            for m, pre, nk in (("c", "dC", "n_targets"), ("ibs", "dIBS", "n_targets_ibs")):
                fx, rs_ = res[(m, "fixed")][1].set_index("pair"), res[(m, "resampled")][1].set_index("pair")
                if p in fx.index:
                    q, qe = fx.loc[p], rs_.loc[p] if p in rs_.index else None
                    pooled.update({pre: q.mean_delta, f"{pre}_lo": q.mean_delta - z * q.se, f"{pre}_hi": q.mean_delta + z * q.se,
                                   f"{pre}_pe_lo": np.nan if qe is None else qe.mean_delta - z * qe.se,
                                   f"{pre}_pe_hi": np.nan if qe is None else qe.mean_delta + z * qe.se,
                                   f"{pre}_p": q.p, nk: int(q.n_targets)})
                else:
                    pooled.update({**dict.fromkeys([pre, f"{pre}_lo", f"{pre}_hi", f"{pre}_pe_lo", f"{pre}_pe_hi", f"{pre}_p"], np.nan), nk: 0})
            rows.append(pooled)
    else:
        raise ValueError("kind must be 'adaptation' or 'models'")
    out = pd.DataFrame(rows, columns=DELTA_COLS)
    out.attrs.update(kind=kind, contrast=contrast if kind == "models" else "adapted − zero-shot", level=level)
    return out[out.target == "pooled"].reset_index(drop=True) if pooled_only else out


def format_delta_table(dt, digits=3, by_target=True, episodes="both"):
    """
    Markdown table of delta_table output:
        | Comparison | Target | ΔC-index | 95% CI (episodes fixed) | 95% CI (episodes resampled) | ΔIBS | ... |
    episodes: 'both' (default), 'fixed' or 'resampled' — which interval columns to show.
    The Target column is dropped when by_target=False or when only pooled rows are present. A pooled ΔIBS that
    rests on fewer targets than the ΔC (runs without calibration rows) is marked '(k/n targets)'. Returns a str.
    """
    if episodes not in ("both", "fixed", "resampled"):
        raise ValueError("episodes must be 'both', 'fixed' or 'resampled'")
    f = lambda v: "–" if pd.isna(v) else f"{v:+.{digits}f}"
    ci = lambda lo, hi: "–" if pd.isna(lo) else f"[{lo:.{digits}f}, {hi:.{digits}f}]"
    show = {"both": ("", "_pe"), "fixed": ("",), "resampled": ("_pe",)}[episodes]
    lab = {"": "95% CI (episodes fixed)", "_pe": "95% CI (episodes resampled)"}
    tgt = by_target and (dt.target != "pooled").any()
    head = ["Comparison"] + (["Target"] if tgt else [])
    for name in ("ΔC-index", "ΔIBS"):
        head += [name] + [lab[x] for x in show]
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] * (1 + tgt) + ["---:"] * (2 + 2 * len(show))) + "|"]
    for _, r in dt.iterrows():
        if not tgt and r.target != "pooled":
            continue
        note = (f" ({int(r.n_targets_ibs)}/{int(r.n_targets)} targets)"
                if r.target == "pooled" and pd.notna(r.dIBS) and r.n_targets_ibs < r.n_targets else "")
        cells = [r.comparison] + ([r.target] if tgt else [])
        for pre in ("dC", "dIBS"):
            cells += [f(r[pre])] + [ci(r[f"{pre}{x}_lo"], r[f"{pre}{x}_hi"]) + (note if pre == "dIBS" and x == show[-1] else "")
                                    for x in show]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def plot_delta(dt, episodes="resampled", show_targets=True, title=None, figsize=None, sig="resampled", target_ci="resampled"):
    """
    Forest plot of delta_table output: ΔC-index (left) and ΔIBS (right) with their 95 % CIs, one block per comparison
    (kind='adaptation': modality x strategy, adapted − zero-shot; kind='models': model pairs), grouped by modality.

    In each block:
        pooled over targets  diamond in the strategy colour; thick bar = CI with episodes fixed, thin longer bar =
                             CI with episodes resampled (episodes='both'); filled if the CI chosen by `sig` excludes 0;
        each target          small dot in the target colour with the CI chosen by `target_ci` (show_targets=True).
    Δ > 0 is better for the C-index, Δ < 0 is better for the IBS (marked under each axis). Comparisons without IBS
    (runs without calibration rows) have an empty right panel.

    Args:
        dt           : output of delta_table (any kind).
        episodes     : 'resampled' (default) | 'fixed' | 'both' — interval(s) drawn for the pooled estimate.
        show_targets : also draw the per-target estimates.
        title        : figure title (default: from dt.attrs).
        figsize      : (width, height) in inches; default grows with the number of comparisons.
        sig          : 'resampled' | 'fixed' — interval that decides the filled diamond (default 'resampled', the
                       interval reported in the tables). With episodes='fixed' / 'resampled' only that bar is drawn and
                       the fill follows it. For zero-shot contrasts the two intervals coincide.
        target_ci    : 'resampled' | 'fixed' — interval of the per-target dots (no bar where that interval is
                       missing; never replaced by the other one). A missing pooled interval raises ValueError.
    Returns the matplotlib Figure.
    """
    if episodes not in ("both", "fixed", "resampled"):
        raise ValueError("episodes must be 'both', 'fixed' or 'resampled'")
    if sig not in ("fixed", "resampled") or target_ci not in ("fixed", "resampled"):
        raise ValueError("sig and target_ci must be 'fixed' or 'resampled'")
    if episodes != "both":
        sig = episodes                     # only one interval drawn: the fill follows it
    sfx_sig, sfx_t = ("_pe" if sig == "resampled" else ""), ("_pe" if target_ci == "resampled" else "")
    comps = list(dict.fromkeys(dt.comparison))
    tg = [short(t) for t in TG if short(t) in set(dt.target)]
    tcol = {short(t): TCOL[t] for t in TG}
    mod_of = lambda c: c.split()[0]
    strat_of = lambda c: c.split()[1].rstrip(":") if len(c.split()) > 1 else ""
    # y positions: blocks of (targets + pooled), a gap between modalities
    n_sub = (len(tg) if show_targets else 0) + 1
    ys, y, prev = {}, 0.0, None
    for c in comps:
        if prev is not None and mod_of(c) != mod_of(prev):
            y += 0.8
        ys[c] = y; y += n_sub * 0.22 + 0.45; prev = c
    height = figsize[1] if figsize else max(2.6, 0.9 + 0.3 * y)
    fig, axes = plt.subplots(1, 2, figsize=figsize or (9.0, height), sharey=True, gridspec_kw=dict(wspace=0.08))
    for ax, pre, name, better in ((axes[0], "dC", "ΔC-index", "better →"), (axes[1], "dIBS", "ΔIBS", "← better")):
        ax.axvline(0, color="0.35", lw=0.8, zorder=0)
        for c in comps:
            d = dt[dt.comparison == c].set_index("target"); y0 = ys[c]
            col = SC.get(strat_of(c), "0.4")
            if show_targets:
                for j, t in enumerate(tg):
                    if t not in d.index or pd.isna(d.loc[t, pre]):
                        continue
                    r_, yy = d.loc[t], y0 + j * 0.22
                    if pd.notna(r_.get(f"{pre}{sfx_t}_lo", np.nan)):          # no bar if that interval is missing
                        ax.plot([r_[f"{pre}{sfx_t}_lo"], r_[f"{pre}{sfx_t}_hi"]], [yy, yy], color=tcol[t], lw=0.9,
                                alpha=0.8, solid_capstyle="butt")
                    ax.plot(r_[pre], yy, "o", ms=3.2, color=tcol[t], zorder=3)
            if "pooled" in d.index and pd.notna(d.loc["pooled", pre]):
                r_, yy = d.loc["pooled"], y0 + (n_sub - 1) * 0.22 + 0.12
                if episodes in ("both", "resampled"):
                    ax.plot([r_[f"{pre}_pe_lo"], r_[f"{pre}_pe_hi"]], [yy, yy], color=col,
                            lw=1.2 if episodes == "both" else 2.4, solid_capstyle="butt", zorder=2)
                if episodes in ("both", "fixed"):
                    ax.plot([r_[f"{pre}_lo"], r_[f"{pre}_hi"]], [yy, yy], color=col, lw=3.2, solid_capstyle="butt", zorder=2)
                lo, hi = r_[f"{pre}{sfx_sig}_lo"], r_[f"{pre}{sfx_sig}_hi"]
                if pd.isna(lo):
                    raise ValueError(f"{c} / {pre}: pooled 95% CI (episodes {sig}) is missing; "
                                     f"use episodes='fixed' for contrasts without episodes")
                excl = lo > 0 or hi < 0
                ax.plot(r_[pre], yy, "D", ms=6.5, mfc=col if excl else "white", mec="k", mew=0.7, zorder=4)
                if pre == "dIBS" and r_.n_targets_ibs < r_.n_targets:       # right of the widest bar drawn
                    x_end = np.nanmax([r_[f"{pre}_hi"] if episodes != "resampled" else np.nan,
                                       r_[f"{pre}_pe_hi"] if episodes != "fixed" else np.nan])
                    ax.annotate(f"{int(r_.n_targets_ibs)}/{int(r_.n_targets)} targets", (x_end, yy), xytext=(4, 0),
                                textcoords="offset points", ha="left", va="center", fontsize=7, color="0.35")
        ax.set_xlabel(f"{name}   ({better})", fontsize=9)
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(axis="x", color="0.92", lw=0.6, zorder=0)
    # y labels at the pooled rows; modality names as group labels
    lab = lambda c: c.replace(": adapted − zero-shot", "")
    yt = [ys[c] + (n_sub - 1) * 0.22 + 0.12 for c in comps]
    axes[0].set_yticks(yt); axes[0].set_yticklabels([lab(c) for c in comps], fontsize=8.5)
    axes[0].invert_yaxis()
    axes[0].set_ylim(y - 0.2, -0.35)
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    strats = [st for st in SC if any(strat_of(c) == st for c in comps)]
    hs = [mpl.lines.Line2D([], [], marker="D", ls="", ms=6, mfc=SC[st], mec="k", label=f"{st} (pooled)") for st in strats]
    which = "episodes resampled" if sig == "resampled" else "episodes fixed"
    hs += [mpl.lines.Line2D([], [], marker="D", ls="", ms=6, mfc="0.5", mec="k", label=f"filled: CI ({which}) excludes 0"),
           mpl.lines.Line2D([], [], marker="D", ls="", ms=6, mfc="white", mec="k", label="open: CI includes 0")]
    if episodes == "both":
        hs += [mpl.lines.Line2D([], [], color="0.4", lw=3.2, label="95% CI, episodes fixed"),
               mpl.lines.Line2D([], [], color="0.4", lw=1.2, label="95% CI, episodes resampled")]
    else:
        hs += [mpl.lines.Line2D([], [], color="0.4", lw=2.4 if episodes == "resampled" else 3.2,
                                label=f"95% CI, episodes {episodes}")]
    if show_targets:
        hs += [mpl.lines.Line2D([], [], marker="o", ls="", ms=4, color=tcol[t], label=t) for t in tg]
        hs += [mpl.lines.Line2D([], [], color="0.5", lw=0.9, label=f"target CI ({'episodes resampled' if target_ci == 'resampled' else 'episodes fixed'})")]
    # below the x-axis labels: offset in inches, converted to figure fraction
    fig.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.5, -0.32 / fig.get_figheight()), ncol=min(len(hs), 5),
               frameon=False, fontsize=7.5)
    kind = dt.attrs.get("kind", "")
    default = ("Adaptation gain: adapted − zero-shot" if kind == "adaptation" else
               f"Model contrasts ({dt.attrs.get('contrast', '')})") + f", {dt.attrs.get('level', '')} level, pooled over targets"
    fig.suptitle(title or default, x=0.02, ha="left", fontsize=10, y=0.995)
    return fig

def plot_zeroshot_adapted(tab, level="patient", scope="mean", adapted_ci="patients+episodes", adaptation_method=None,
                          reps=FIG1_REPS, chance_band=False, ax=None, title_prefix="", **filters):
    """
    Zero-shot C (open) and adapted C (filled) per target with 95 % bootstrap CI, from the trainer's test
    predictions (adaptation_delta_ci); dotted line = C of 0.5. With chance_band=True, a grey bar behind each model
    shows its chance band (its own risks, outcomes permuted across test patients; also behind the adapted marker
    if adaptation_delta_ci(null_adapted=True)).

    Args:
        tab        : output of adaptation_delta_ci.
        level      : 'patient' or 'slide' C-index.
        scope      : 'mean' = mean over the run's repetitions (W&B test_metric_* scope) | 'rep0' = first split (seed 333).
        adapted_ci : 'patients' (this set of episodes) | 'patients+episodes' (a random episode; scope 'mean' only).
        adaptation_method, reps, **filters : run selection, see fig1_table.
        chance_band: draw the per-model permutation chance bands (null_* columns of tab; off by default).
        ax         : existing Axes to draw on; a new figure is created if None.
        title_prefix: e.g. "A  " when used as a panel of a composite figure.
    """
    if scope not in ("mean", "rep0") or adapted_ci not in ("patients", "patients+episodes"):
        raise ValueError("scope must be 'mean' or 'rep0'; adapted_ci 'patients' or 'patients+episodes'")
    if scope == "rep0" and adapted_ci != "patients":
        raise ValueError("the patients+episodes interval is only available for scope='mean'")
    g = fig1_table(tab, level=level, adaptation_method=adaptation_method, reps=reps, **filters)
    sfx = "" if scope == "mean" else "_rep0"
    a_lo, a_hi = (f"c_adapted{sfx}_ci_lo", f"c_adapted{sfx}_ci_hi") if adapted_ci == "patients" else \
                 ("c_adapted_ci_pe_lo", "c_adapted_ci_pe_hi")
    n_lo = "null_lo" if scope == "mean" else "null_rep0_lo"

    if ax is None:
        fig, a = plt.subplots(figsize=(7, 4.8))
    else:
        a, fig = ax, ax.figure
    dx = 0.8 / len(reps)
    for i, t in enumerate(TG):
        if t not in g.index.get_level_values(0):
            continue
        gt = g.loc[t]
        for j, k in enumerate(reps):
            if k not in gt.index:
                continue
            r, x = gt.loc[k], i - 0.4 + (j + 0.25) * dx
            mod, st = k.split("_")
            cb, ca = r[f"c_base{sfx}"], r[f"c_adapted{sfx}"]
            for col, xx in ((n_lo, x), (n_lo.replace("null", "null_adapted"), x + 0.45 * dx)):   # chance bands
                if chance_band and col in r and pd.notna(r[col]):
                    hi = r[col.replace("_lo", "_hi")]
                    a.add_patch(mpl.patches.Rectangle((xx - 0.2 * dx, r[col]), 0.4 * dx, hi - r[col],
                                                      color="0.85", lw=0, zorder=0))
            a.errorbar(x, cb, yerr=[[cb - r[f"c_base{sfx}_ci_lo"]], [r[f"c_base{sfx}_ci_hi"] - cb]], fmt=MK[mod],
                       mfc="white", mec=SC[st], ecolor=SC[st], ms=5, lw=0.8)
            a.errorbar(x + 0.45 * dx, ca, yerr=[[ca - r[a_lo]], [r[a_hi] - ca]], fmt=MK[mod], color=SC[st],
                       mec="k", mew=0.4, ecolor=SC[st], ms=5, lw=0.8)
    a.axhline(0.5, color="0.4", lw=0.7, ls=":")
    a.set_xticks(range(len(TG))); a.set_xticklabels([short(t) for t in TG])
    a.set_xlim(-0.5, len(TG) - 0.5)
    a.set_ylabel(f"C-index ({level} level, {'mean over splits' if scope == 'mean' else 'seed-333 split'})")
    a.set_title(f"{title_prefix}Zero-shot (open) and adapted (filled) C, 95% bootstrap CI", loc="left", fontweight="bold")
    hs = [mpl.lines.Line2D([], [], marker=MK[m], ls="", color="0.3", label=m) for m in MK] + \
         [mpl.lines.Line2D([], [], marker="o", ls="", color=SC[s], label=s) for s in ["PFL", "MeL"]] + \
         ([mpl.patches.Patch(color="0.85", label="chance band (own risks, permuted outcomes)")] if chance_band else [])
    a.legend(handles=hs, fontsize=8, frameon=False, ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.09))
    return fig


def plot_paired_contrasts(contr, pool, level="patient", pairs=FIG1_PAIRS, ax=None, title_prefix="", analysis_name="modality"):
    """
    Paired test-split contrasts between representations (paired_contrasts) with 95 % bootstrap CI per target,
    and pooled over targets (diamond, 95 % CI from the pooled SE; p and Holm-adjusted p).

    Args:
        contr, pool : outputs of paired_contrasts (same level as `level`).
        level       : 'patient' or 'slide' C-index (axis label only).
        pairs       : contrasts shown (values of contr.pair).
        ax          : existing Axes to draw on; a new figure is created if None.
        title_prefix: e.g. "B  " when used as a panel of a composite figure.
    """
    if ax is None:
        fig, c = plt.subplots(figsize=(6.2, 4.8))
    else:
        c, fig = ax, ax.figure
    pl = pool.set_index("pair")
    for i, p in enumerate(pairs):
        gp = contr[(contr.pair == p) & contr.paired].set_index("target")
        for j, t in enumerate(TG):
            if t in gp.index:
                d = gp.loc[t]
                c.errorbar(d.delta, i - 0.3 + j * 0.12, xerr=[[d.delta - d.ci_lo], [d.ci_hi - d.delta]], fmt="o",
                           color=TCOL[t], ms=4, lw=0.8)
        if p in pl.index:
            c.errorbar(pl.loc[p, "mean_delta"], i + 0.36, xerr=1.96 * pl.loc[p, "se"], fmt="D", color="k", ms=6, lw=1.4)
            c.text(1.02, i + 0.36, f"p={pl.loc[p, 'p']:.2g}\nHolm {pl.loc[p, 'p_holm']:.2g}", fontsize=8, va="center",
                   transform=c.get_yaxis_transform())
    c.axvline(0, color="0.4", lw=0.7)
    c.set_yticks(range(len(pairs))); c.set_yticklabels([p.replace("_", " ") for p in pairs], fontsize=9)
    c.invert_yaxis(); c.set_xlabel(f"ΔC-index, test splits ({level} level, 95% CI)")
    c.legend(handles=[mpl.lines.Line2D([], [], marker="o", ls="", color=TCOL[t], label=short(t)) for t in TG] +
             [mpl.lines.Line2D([], [], marker="D", ls="", color="k", label="pooled")],
             fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=6)
    kind = "zero-shot" if contr.attrs.get("contrast", "base") == "base" else "adapted"
    c.set_title(f"{title_prefix}Paired {kind} contrasts ({analysis_name})", loc="left", fontweight="bold")
    return fig


# ============================================================================= 2. representation diagnostics
def _rep_name(stem):
    """
    File stem -> representation name used in the tables: 'WSI_PFL' -> 'WSI|PFL', 'inputs' unchanged.

    Args:
        stem : file stem of a .npz, e.g. 'WSI_PFL' or 'inputs'.
    """
    return "inputs" if stem == "inputs" else stem.replace("_", "|", 1)


# summary columns of earlier versions that are no longer part of the analysis: dropped when old cached files are read
REMOVED_COLUMNS = ("mmd", "frechet", "eff_rank_target", "eff_rank_ratio", "conflict_share", "coverage", "top_donor",
                   "top_donor_frac", "balance_ratio")


def layer_summary(M, M_risk=None, protocol=None, npc=16):
    """
    One row per target with the section-2 diagnostics of one (representation, layer), in the shared space M:
        n, event_rate        target size and share of patients with an event
        domain_auc           5-fold CV AUC of a logistic classifier separating pooled sources from the target
                             (sm.domain_auc; covariate shift / domain separability)
        within_cv_c          in-domain ceiling: 5-fold CV C of a ridge Cox fitted on the target (sm.cv_cindex on the
                             same 16-PC space; = diagonal of the transfer matrix)
        cos_pool_target, cos_lo, cos_hi
                             prognostic alignment: cosine between the pooled-source and the target ridge-Cox
                             coefficients, with a 95 % bootstrap interval over target patients (sm.prognostic_alignment)
        cal_slope*, revision_lr, revision_p
                             calibration slope of the pooled-source linear predictor in the target and the
                             likelihood-ratio test of a target refit (sm.calibration_slope)
        probe_*              protocol-matched linear probe (sm.fewshot_probe), averaged over the target splits
        model_zero_shot, model_zero_shot_all
                             the network's own zero-shot C (layer 'risk'): mean over the protocol test splits and on
                             the whole target cohort (sm.risk_cindex)
    The values are the same as the corresponding columns of sm.shift_summary (same functions, same arguments);
    shift_summary is not called because it also computes metrics that are no longer used.

    Args:
        M        : representation dict from shift_embeddings.to_M (pooled standardisation + 50-PC PCA).
        M_risk   : optional to_M of the 'risk' layer of the same model (standardize=False) for the model zero-shot C.
        protocol : {target: [(train_ids, test_ids, [episode_ids, ...]), ...]} (D['protocol']); None -> splits drawn
                   by shift_metrics.target_splits.
        npc      : number of principal components of the ridge-Cox space (sm._space).
    Returns: DataFrame, one row per target of M.
    """
    srcs = M["source_names"]
    pool = np.vstack([M["Xz_by"][c] for c in srcs])
    Z = sm._space(M, npc)
    rows = []
    for tgt in M["targets"]:
        t, e = sm._surv(M, tgt)
        al = sm.prognostic_alignment(M, tgt, npc=npc)
        sp = sm.ids_to_splits(M, tgt, protocol[tgt]) if protocol is not None else None
        pr = sm.fewshot_probe(M, tgt, splits=sp).mean(numeric_only=True)
        row = dict(target=tgt, n=len(t), event_rate=float(e.mean()),
                   domain_auc=sm.domain_auc(pool, M["Xz_by"][tgt]),
                   within_cv_c=sm.cv_cindex(Z[tgt], t, e),
                   cos_pool_target=al["cos_pool_target"], cos_lo=al["cos_lo"], cos_hi=al["cos_hi"],
                   **sm.calibration_slope(M, tgt, npc=npc),
                   probe_zero_shot=pr["zero_shot"], probe_few_scratch=pr["few_scratch"],
                   probe_few_prior=pr["few_prior"], probe_full=pr["full_target"],
                   probe_prior_gain=pr["prior_gain"], probe_adapt_gain=pr["adapt_gain"])
        if M_risk is not None and tgt in M_risk["names"]:
            rc = sm.risk_cindex(M_risk, tgt, splits=sm.ids_to_splits(M_risk, tgt, protocol[tgt]) if protocol is not None else None)
            row.update(model_zero_shot=rc["risk_c_splits"], model_zero_shot_all=rc["risk_c_all"])
        rows.append(row)
    return pd.DataFrame(rows)


def _diag_job(E_rep, rep, layer, out_dir, protocol=None):
    """
    One section-2 job: the diagnostics of one (representation, layer); results are cached as CSVs.

    Builds the representation matrix M with shift_embeddings.to_M (pooled standardisation + 50-component pooled
    PCA over sources and targets) and, if the representation has a 'risk' layer, M_risk (raw risk). Then runs
        layer_summary         one row per target: domain AUC, in-domain ceiling, prognostic alignment, calibration
                              slope, linear probe (means), model zero-shot C
        sm.fewshot_probe      linear analogue of the evaluation protocol (one row per target split)
        sm.transfer_matrix    single-cohort -> single-cohort ridge-Cox C (diagonal = 5-fold CV)
    and writes summary_/probe_/transfer_<tag>.csv in out_dir. Skipped if the summary file already exists.
    Args:
        E_rep   : one entry of D['E']: dict(meta, emb={layer: array}, info).
        rep     : representation name used in the tables, e.g. 'WSI|PFL'.
        layer   : layer to analyse, a key of E_rep['emb'] (e.g. 'wsi_emb').
        out_dir : cache folder for the per-job CSV files.
        protocol: {target: trainer_protocol(...)} (D['protocol']); the probe and the model zero-shot C then use the
                  trainer's splits and episodes. None -> splits drawn by shift_metrics.target_splits.
    Returns the job tag '<rep>__<layer>'.
    """
    tag = f"{rep.replace('|', '_')}__{layer}"
    f_sum = os.path.join(out_dir, f"summary_{tag}.csv")
    if os.path.exists(f_sum):
        return tag
    warnings.filterwarnings("ignore")
    # pooled standardisation + 50-PC pooled PCA over sources and targets (shift_embeddings.to_M)
    M = to_M(E_rep, layer, SRC, TG)
    # raw risk layer, for the model's own zero-shot C
    Mr = to_M(E_rep, "risk", SRC, TG, standardize=False) if "risk" in E_rep["emb"] else None
    s = layer_summary(M, M_risk=Mr, protocol=protocol); s.insert(0, "layer", layer); s.insert(0, "rep", rep)
    s["dim"], s["pca_var"] = M["dim_used"], M["pca_var"]
    pr = pd.concat([sm.fewshot_probe(M, t, splits=sm.ids_to_splits(M, t, protocol[t]) if protocol else None).assign(target=t)
                    for t in TG]); pr.insert(0, "layer", layer); pr.insert(0, "rep", rep)
    tm = sm.transfer_matrix(M).stack().rename("C").reset_index(); tm.columns = ["train", "test", "C"]; tm["rl"] = tag
    pr.to_csv(os.path.join(out_dir, f"probe_{tag}.csv"), index=False)
    tm.to_csv(os.path.join(out_dir, f"transfer_{tag}.csv"), index=False)
    s.to_csv(f_sum, index=False)
    return tag


def representation_diagnostics(D, n_jobs=6, recompute=False, skip_layers=("risk", "rna_hidden")):
    """
    Section 2 — run _diag_job for every (representation, layer) and gather the results.

    Layers in skip_layers are left out ('risk' is a scalar, 'rna_hidden' is redundant with rna_emb). Jobs run in
    parallel with joblib processes (n_jobs); if process pools are not allowed, they run sequentially. Results are
    cached in <out>/tables/shift_full_trainer/: delete the folder or pass recompute=True to rerun. The linear probe
    and the model zero-shot C use the trainer's protocol (D['protocol']: 5 repetitions of split + episodes).
    Cached summaries written by earlier versions are reused; their columns in REMOVED_COLUMNS are dropped
    (and donors_*.csv files are ignored), so no recomputation is needed.

    Args:
        D           : analysis dictionary returned by load_all (E embeddings, meta patient table, index, splits, perf, ssgsea, P paths).
        n_jobs      : number of parallel worker processes.
        recompute   : if True, delete the cached CSVs and recompute every job.
        skip_layers : layer names that are not analysed.
    Returns:
        dict(ss=summary rows (+ columns tgt, rl='<rep>:<layer>'), probe=probe rows, transfer=long transfer matrices).
    """
    from joblib import Parallel, delayed
    # folder name records the split source: older caches (self-drawn splits, tables/shift_full/) are not reused
    out_dir = os.path.join(D["P"]["out"], "tables", "shift_full_trainer"); os.makedirs(out_dir, exist_ok=True)
    if recompute:
        for f in glob.glob(os.path.join(out_dir, "*.csv")):
            os.remove(f)
    # one job per (representation file, layer); cached jobs are skipped
    jobs = [(stem, _rep_name(stem), l) for stem, e in D["E"].items() for l in e["emb"] if l not in skip_layers]
    todo = [j for j in jobs if not os.path.exists(os.path.join(out_dir, f"summary_{j[1].replace('|', '_')}__{j[2]}.csv"))]
    print(f"{len(jobs)} representation×layer jobs, {len(todo)} to compute")
    try:
        Parallel(n_jobs=n_jobs, verbose=5)(delayed(_diag_job)(D["E"][stem], rep, l, out_dir, D["protocol"]) for stem, rep, l in todo)
    except (PermissionError, OSError) as err:          # e.g. sandboxed process pools
        print(f"process pool unavailable ({err}); running sequentially (~10 s per job)")
        for stem, rep, l in todo:                       # threads are NOT safe here (shared numpy/warnings state)
            _diag_job(D["E"][stem], rep, l, out_dir, D["protocol"]); print("done", rep, l, flush=True)
    read = lambda p: pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(out_dir, p)))], ignore_index=True)
    ss = read("summary_*.csv").drop(columns=list(REMOVED_COLUMNS), errors="ignore")
    ss["tgt"] = ss.target.map(short); ss["rl"] = ss.rep + ":" + ss.layer
    return dict(ss=ss, probe=read("probe_*.csv"), transfer=read("transfer_*.csv"))


def tmat(R, rl):
    """
    Transfer matrix (train cohort x test cohort, values = C) of one '<rep>__<layer>' tag from R['transfer'].

    Args:
        R  : section-2 results returned by representation_diagnostics (ss, probe, transfer).
        rl : job tag '<rep>__<layer>' with '|' written as '_', e.g. 'inputs__wsi_input' or 'WSI_PFL__wsi_emb'.
    """
    t = R["transfer"]
    return t[t.rl == rl].pivot(index="train", columns="test", values="C")


def _diag_rows(R, layer_set, reps=DIAG_REPS):
    """
    Rows of the shift summary for the models `reps` on one layer set, one row per model x target:
        'primary'     encoder output of each model (rna_emb / wsi_emb; fused for MM) = PRIM;
        'head_hidden' hidden layer of the survival head.
    R: output of representation_diagnostics (uses R['ss']) or the saved DIAGNOSTICS__ShiftSummary table itself.
    The same models enter every layer set, so correlations from the two sets can be compared.
    """
    ss = R["ss"] if isinstance(R, dict) else R
    d = ss[ss.rep.isin(reps)]
    if layer_set == "primary":
        d = d[d.layer == d.rep.str.split("|").str[0].map(PRIM_LAYER)]
    elif layer_set == "head_hidden":
        d = d[d.layer == "head_hidden"]
    else:
        raise ValueError("layer_set must be 'primary' or 'head_hidden'")
    if d.duplicated(["rep", "target"]).any():
        raise ValueError(f"{layer_set}: several rows per (model, target)")
    missing = sorted(set(reps) - set(d.rep))
    if missing:
        raise ValueError(f"{layer_set}: no rows for {missing}")
    return d


def diagnostics_correlations(R, metrics=("cos_pool_target", "cal_slope", "domain_auc", "within_cv_c", "probe_zero_shot"),
                             reps=DIAG_REPS):
    """
    Section 2.6 — Spearman correlation of every diagnostic with the trained models' zero-shot C, computed against
    two outcomes:
        rho / p                 C on the WHOLE target cohort (model_zero_shot_all): external-validation standard
                                for a model that never saw the target, the most precise estimate;
        rho_splits / p_splits   mean C over the runs' test splits (model_zero_shot, the same repetitions as W&B).

    Both layer sets (primary, head_hidden; see _diag_rows) use the same models `reps` (default: the six trained main
    models, Cox-only MM) and the same targets, so a diagnostic can be compared across layer sets and across metrics
    only WITHIN the same layer set. p-values treat the n = models x targets points as independent (6 models share
    each target): descriptive.

    Args:
        R       : output of representation_diagnostics (uses R['ss']) or the saved shift-summary table.
        metrics : diagnostic columns to correlate.
        reps    : models '<modality>|<strategy>' (add 'MMcontr|PFL', 'MMcontr|MeL' for the contrastive model).
    Returns: DataFrame [layer_set, metric, rho, p, rho_splits, p_splits, n].
    """
    rows = []
    for name in ("primary", "head_hidden"):
        d = _diag_rows(R, name, reps)
        for m in metrics:
            if m not in d:
                continue
            rho, p = spearmanr(d[m], d.model_zero_shot_all, nan_policy="omit")
            rs_, ps_ = spearmanr(d[m], d.model_zero_shot, nan_policy="omit")
            rows.append(dict(layer_set=name, metric=m, rho=rho, p=p, rho_splits=rs_, p_splits=ps_, n=int(d[m].notna().sum())))
    return pd.DataFrame(rows)


def partial_spearman(x, y, z):
    """
    Spearman correlation of x and y controlling for z: Pearson correlation of the residuals of rank(x) and rank(y)
    after a linear regression on rank(z). p from t = r·sqrt((n − 3) / (1 − r²)), n − 3 degrees of freedom.
    Returns (rho, p).
    """
    from scipy.stats import rankdata, t as t_dist
    x, y, z = (np.asarray(v, float) for v in (x, y, z))
    ok = ~(np.isnan(x) | np.isnan(y) | np.isnan(z))
    rx, ry, rz = (rankdata(v[ok]) for v in (x, y, z))
    res = lambda a: a - np.polyval(np.polyfit(rz, a, 1), rz)
    r = float(np.corrcoef(res(rx), res(ry))[0, 1])
    n = int(ok.sum())
    p = float(2 * t_dist.sf(abs(r) * np.sqrt((n - 3) / max(1 - r ** 2, 1e-12)), n - 3))
    return r, p


def alignment_vs_indomain(R, layer_sets=("primary", "head_hidden"), reps=DIAG_REPS, outcome="model_zero_shot_all"):
    """
    Is prognostic alignment more than a proxy for how prognostic the target is on its own?

    Per layer set, over the models `reps` x targets (one point each), with
        alignment    = cos_pool_target (pooled-source vs target ridge-Cox direction),
        in-domain C  = within_cv_c     (5-fold CV C of a ridge Cox fitted on the target, same layer),
        zero-shot C  = `outcome`       (model_zero_shot_all: whole target cohort; model_zero_shot: runs' splits):
    the three pairwise Spearman correlations and the two partial correlations
        partial ρ(alignment, zero-shot C | in-domain C),   partial ρ(in-domain C, zero-shot C | alignment).
    loto_min / loto_max: range of the same statistic when one target is left out (robustness to a single cohort).
    p-values treat the points as independent (models share targets): descriptive.

    Args:
        R          : output of representation_diagnostics or the saved shift-summary table.
        layer_sets : any of 'primary', 'head_hidden' (see _diag_rows).
        reps       : models '<modality>|<strategy>'.
        outcome    : 'model_zero_shot_all' | 'model_zero_shot'.
    Returns: DataFrame [layer_set, quantity, rho, p, loto_min, loto_max, n, n_targets].
    """
    A, I, Z = "cos_pool_target", "within_cv_c", outcome
    stats = [("ρ(alignment, zero-shot C)",               lambda d: spearmanr(d[A], d[Z])),
             ("ρ(in-domain C, zero-shot C)",             lambda d: spearmanr(d[I], d[Z])),
             ("ρ(alignment, in-domain C)",               lambda d: spearmanr(d[A], d[I])),
             ("partial ρ(alignment, zero-shot C | in-domain C)", lambda d: partial_spearman(d[A], d[Z], d[I])),
             ("partial ρ(in-domain C, zero-shot C | alignment)", lambda d: partial_spearman(d[I], d[Z], d[A]))]
    rows = []
    for ls in layer_sets:
        d = _diag_rows(R, ls, reps).dropna(subset=[A, I, Z])
        for name, f in stats:
            rho, p = f(d)
            loto = [f(d[d.target != t])[0] for t in sorted(d.target.unique())]
            rows.append(dict(layer_set=ls, quantity=name, rho=float(rho), p=float(p), loto_min=min(loto),
                             loto_max=max(loto), n=len(d), n_targets=d.target.nunique()))
    return pd.DataFrame(rows)

def plot_cosine_vs_zeroshot(D, R, ax=None, outcome="model_zero_shot"):
    """
    Prognostic alignment vs zero-shot transfer (the former panel C of validation_zero_shot.png).

    x = cosine between the pooled-source and the target ridge-Cox directions (cos_pool_target, primary layer of
    each trained model), y = the network's zero-shot C, by default the mean over the 5 target test splits of the runs
    (model_zero_shot: split r = _split_target(seed 333 + r), the test patients of the reported results).
    One point per trained main model (DIAG_REPS: RNA / WSI / Cox-only MM x PFL / MeL) x target; marker = modality,
    colour = strategy. The text gives the Spearman correlation, the partial correlation controlling for the target's
    in-domain C (within_cv_c, see alignment_vs_indomain), and the domain-AUC correlation, all on the same points and
    against the same y.

    Args:
        D       : analysis dictionary from load_all (not used here; kept so that all section functions share the same signature).
        R       : section-2 results returned by representation_diagnostics (ss, probe, transfer), or the saved shift summary.
        ax      : optional matplotlib Axes to draw into (e.g. a panel of a larger figure); a new figure if None.
        outcome : 'model_zero_shot' (mean over the 5 test splits, default) | 'model_zero_shot_all' (whole target cohort).
    Returns the matplotlib Figure.
    """
    ylab = {"model_zero_shot": "Model zero-shot C, mean over the 5 target test splits",
            "model_zero_shot_all": "Model zero-shot C, whole target cohort"}
    if outcome not in ylab:
        raise ValueError(f"outcome must be one of {list(ylab)}")
    if ax is None:
        fig, ax = plt.subplots(figsize=(6.5, 5.5))
    else:
        fig = ax.figure
    d = _diag_rows(R, "primary").dropna(subset=[outcome])    # the rows of diagnostics_correlations / alignment_vs_indomain
    y = d[outcome]
    for (_, r_), yy in zip(d.iterrows(), y):
        mod, st = r_.rep.split("|")
        ax.plot(r_.cos_pool_target, yy, MK[mod], color=SC[st], ms=7, mec="k", mew=0.4)
        ax.annotate(r_.tgt, (r_.cos_pool_target, yy), fontsize=7, xytext=(3, 2), textcoords="offset points", color="0.35")
    rho, p = spearmanr(d.cos_pool_target, y, nan_policy="omit")
    rho_pc, p_pc = partial_spearman(d.cos_pool_target, y, d.within_cv_c)
    rho_auc, p_auc = spearmanr(d.domain_auc, y, nan_policy="omit")                     # same layers, models and y
    ax.text(0.02, 0.98, f"Spearman ρ = {rho:.2f} (p = {p:.1g}, n = {len(d)})\n"
                        f"partial ρ | target in-domain C = {rho_pc:.2f} (p = {p_pc:.1g})\n"
                        f"domain AUC vs zero-shot C: ρ = {rho_auc:.2f} (p = {p_auc:.1g})",
            transform=ax.transAxes, fontsize=9, va="top")
    ax.axvline(0, color="0.5", lw=0.6)
    ax.set_xlabel("Prognostic alignment cos(source Cox β, target Cox β)")
    ax.set_ylabel(ylab[outcome])
    ax.legend(handles=[mpl.lines.Line2D([], [], marker=MK[m], ls="", color="0.3", label=m) for m in MK] +
                      [mpl.lines.Line2D([], [], marker="o", ls="", color=SC[s], label=s) for s in ["PFL", "MeL"]],
              fontsize=8, frameon=False, loc="lower right", ncol=2)
    ax.set_title("Zero-shot C tracks prognostic alignment, not domain separability", loc="left", fontweight="bold")
    return fig

def plot_validation(D, R):
    """
    Figure validation_zero_shot.png (the former panel A, W&B vs recomputed zero-shot C, was removed: the check is
    kept as the validate_zero_shot table).
    A: linear probe zero-shot on head_hidden vs the network's zero-shot C (does a source ridge Cox on the
       penultimate layer reproduce the network's transfer?).
    B: the four linear probe regimes (zero-shot, few-shot scratch, few-shot shrunk to source, full target) per
       representation, averaged over targets and splits.
    C: prognostic alignment (cosine of source vs target Cox directions) vs whole-cohort zero-shot C, with the
       domain-AUC correlation for comparison.

    Args:
        D   : analysis dictionary from load_all (not used here; kept so that all section functions share the same signature).
        R   : section-2 results returned by representation_diagnostics (ss, probe, transfer).
    """
    ss = R["ss"]
    fig, ax = plt.subplots(1, 2, figsize=(21, 5.8), gridspec_kw=dict(wspace=0.45, width_ratios=[1, 1.35]))
    b = ax[0]; d = ss[ss.layer == "head_hidden"]
    for _, r_ in d.iterrows():
        mod, st = r_.rep.split("|"); b.plot(r_.probe_zero_shot, r_.model_zero_shot, MK[mod], color=SC[st], ms=7, mec="k", mew=0.4)
    dt = d[d.rep.str.contains("PFL|MeL")]; rho, p = spearmanr(dt.probe_zero_shot, dt.model_zero_shot)
    b.plot([0.35, 0.75], [0.35, 0.75], color="0.5", lw=0.7, ls="--")
    b.text(0.03, 0.97, f"PFL+MeL: ρ={rho:.2f} (p={p:.1g}, n={len(dt)})\nDL (blue) = random-init head: arbitrary direction", transform=b.transAxes, fontsize=9, va="top")
    b.set_xlabel("Linear probe zero-shot (head_hidden, source ridge-Cox)"); b.set_ylabel("Model zero-shot C (mean of 5 splits)")
    b.set_title("A  Linear probe reproduces the network's transfer", loc="left", fontweight="bold")

    c = ax[1]
    order = ["inputs:rna_input", "RNA|DL:head_hidden", "RNA|PFL:head_hidden", "RNA|MeL:head_hidden", "inputs:wsi_input",
             "WSI|DL:head_hidden", "WSI|PFL:head_hidden", "WSI|MeL:head_hidden", "MM|DL:head_hidden", "MM|PFL:head_hidden", "MM|MeL:head_hidden"]
    order = [o for o in order if o in set(ss.rl)]
    g = ss.groupby("rl")[["probe_zero_shot", "probe_few_scratch", "probe_few_prior", "probe_full"]].mean().loc[order]
    lab = {"probe_zero_shot": "zero-shot (source fit)", "probe_few_scratch": "few-shot, scratch (~DL)",
           "probe_few_prior": "few-shot, shrunk to source (~adapt)", "probe_full": "full target train (ceiling)"}
    pc = {"probe_zero_shot": "#444444", "probe_few_scratch": "tab:blue", "probe_few_prior": "tab:purple", "probe_full": "0.75"}
    for j, col in enumerate(g.columns):
        c.bar(np.arange(len(g)) - 0.3 + j * 0.2, g[col], 0.2, color=pc[col], label=lab[col])
    c.set_xticks(range(len(g))); c.set_xticklabels([o.replace("inputs:", "input ").replace(":head_hidden", "").replace("_input", "") for o in order], rotation=45, ha="right")
    c.set_ylim(0.48, 0.66); c.axhline(0.5, color="0.4", lw=0.6, ls=":"); c.set_ylabel("Test C-index (mean of 5 targets × 5 splits)")
    c.legend(fontsize=8, frameon=False, ncol=2, loc="upper left"); c.set_title("B  Linear protocol analogue: 20-patient episodes", loc="left", fontweight="bold")

    return fig

# ============================================================================= 3. single-source transfer matrices
def plot_transferability(D, R, ct, layers=(("inputs__rna_input", "A  RNA input: source → target ridge-Cox C"),
                                           ("inputs__wsi_input", "B  WSI input (CONCH mean): source → target C"))):
    """
    Figure transferability.png: single-source -> target transfer matrices (one heatmap per entry of `layers`).
    Rows = the 9 source cohorts (with their event counts) + the target's own 5-fold CV C (in-domain ceiling, the
    diagonal of the transfer matrix); columns = the 5 targets; value = test C of a ridge Cox fitted on the source
    (16 PCs of the shared space, sm.transfer_matrix). C < 0.5 (blue) = the source's prognostic direction is reversed
    in the target.

    Args:
        D      : analysis dictionary from load_all (not used here; kept so that all section functions share the same signature).
        R      : section-2 results returned by representation_diagnostics (uses R['transfer']).
        ct     : cohort table (1st output of cohort_table), for the source event counts.
        layers : ((job tag '<rep>__<layer>', panel title), ...); default = the two raw-input spaces.
    """
    fig, ax = plt.subplots(1, len(layers), figsize=(6.6 * len(layers), 5), gridspec_kw=dict(wspace=0.6), squeeze=False)
    ev = ct.set_index("cohort")["events"]
    for a, (rl, ttl) in zip(ax[0], layers):
        m_ = tmat(R, rl)
        H = pd.concat([m_.loc[SRC, TG], pd.DataFrame([[m_.loc[t, t] for t in TG]], index=["target CV"], columns=TG)])
        im = a.imshow(H.values, cmap="RdBu_r", vmin=0.35, vmax=0.65, aspect="auto")
        for (r_, c_), v in np.ndenumerate(H.values):
            a.text(c_, r_, f"{v:.2f}", ha="center", va="center", fontsize=8, color="w" if abs(v - 0.5) > 0.12 else "k")
        a.axhline(len(SRC) - 0.5, color="k", lw=1.2)
        a.set_xticks(range(len(TG))); a.set_xticklabels([short(t) for t in TG], fontsize=10); a.set_yticks(range(len(H)))
        a.set_yticklabels([f"{short(s)} ({int(ev[s])} ev)" for s in SRC] + ["target 5-fold CV"], fontsize=9)
        a.set_title(ttl, loc="left", fontweight="bold"); fig.colorbar(im, ax=a, fraction=0.045, label="C-index")
    return fig


# ============================================================================= 4. DL competitiveness
def dl_table(D, R, nf):
    """
    Section 4 — is direct learning (training from scratch on 20 target patients) competitive?

    One row per (modality RNA/WSI, target), from the W&B adapted C of DL, PFL and MeL-MIX:
        DL_minus_PFL / DL_minus_MeL / DL_minus_best   gaps to the transfer strategies
        chance_q975, DL_in_chance_band                patient-level chance band of the test split (noise_floor)
        PFL_zs_whole, MeL_zs_whole                    whole-cohort zero-shot C of the transfer models
        PFL_cos, MeL_cos                              prognostic alignment on head_hidden (strength of the prior)
        probe_scratch_DLrep                           20-patient ridge Cox on the random-init (DL) features
        probe_full_input                              full-target ridge Cox on the raw input (in-domain ceiling)
    Note: W&B C is slide-level, the chance band patient-level (approximate reference).

    Args:
        D  : analysis dictionary from load_all (uses D['perf']).
        R  : section-2 results returned by representation_diagnostics (ss, probe, transfer).
        nf : noise-floor table, one row per target x representation (1st output of noise_floor).
    """
    perf, ss = _perf_one_per_key(D["perf"], "dl_table"), R["ss"]
    P_ = perf[perf.variant.isin(["DL", "PFL", "MeL-MIX"]) & perf.modality.isin(["RNA_only", "WSI_only"])].copy()
    P_["mod"] = P_.modality.str.split("_").str[0]; P_["tgt"] = P_.target.map(short)
    w = P_.pivot_table(index=["mod", "tgt"], columns="variant", values="adapted_mean")
    w["DL_minus_PFL"] = w.DL - w.PFL; w["DL_minus_MeL"] = w.DL - w["MeL-MIX"]; w["DL_minus_best"] = w.DL - w[["PFL", "MeL-MIX"]].max(1)
    nb = nf.groupby("target").null_q975.first(); nb.index = nb.index.map(short)
    # chance band of the patient-level test split (approximate reference for the slide-level W&B values)
    w["chance_q975"] = [nb[t] for _, t in w.index]; w["DL_in_chance_band"] = w.DL <= w.chance_q975
    S_ = ss.set_index(["rep", "layer", "tgt"])
    for st in ["PFL", "MeL"]:
        w[f"{st}_zs_whole"] = [S_.loc[(f"{m}|{st}", EMB_KEY[m], t), "model_zero_shot_all"] for m, t in w.index]
        w[f"{st}_cos"] = [S_.loc[(f"{m}|{st}", "head_hidden", t), "cos_pool_target"] for m, t in w.index]
    w["probe_scratch_DLrep"] = [S_.loc[(f"{m}|DL", EMB_KEY[m], t), "probe_few_scratch"] for m, t in w.index]
    w["probe_full_input"] = [S_.loc[("inputs", f"{m.lower()}_input", t), "probe_full"] for m, t in w.index]
    return w


def plot_dl(D, w):
    """
    Figure dl_competitive.png.
    A: DL / PFL / MeL adapted C per target vs the chance band.
    B: DL - PFL vs PFL prognostic alignment (does DL win only where the source prior is weak?).
    C: DL network result vs a ridge Cox fitted on one 20-patient episode of the same random features.

    Args:
        D : analysis dictionary from load_all (not used here; kept so that all section functions share the same signature).
        w : table returned by dl_table.
    """
    fig, ax = plt.subplots(1, 3, figsize=(17, 5), gridspec_kw=dict(wspace=0.38))
    a = ax[0]; tg5 = [short(t) for t in TG]
    for k, mod in enumerate(["RNA", "WSI"]):
        for i, t in enumerate(tg5):
            x0 = i + (k - 0.5) * 0.42; nl = w.loc[(mod, t), "chance_q975"]
            a.add_patch(mpl.patches.Rectangle((x0 - 0.18, 1 - nl), 0.36, 2 * nl - 1, color="0.92", zorder=0))
            for j, (v, st) in enumerate([("DL", "DL"), ("PFL", "PFL"), ("MeL-MIX", "MeL")]):
                a.plot(x0 + (j - 1) * 0.11, w.loc[(mod, t), v], MK[mod], color=SC[st], ms=7, mec="k", mew=0.4)
    a.set_xticks(range(5)); a.set_xticklabels(tg5, fontsize=10); a.set_ylim(0.4, 0.68); a.axhline(0.5, color="0.4", lw=0.6, ls=":")
    a.set_ylabel("Adapted C-index (W&B, mean over the runs' splits and episodes)")
    a.legend(handles=[mpl.lines.Line2D([], [], marker=MK[m], ls="", color="0.3", label=f"{m} (left/right)") for m in ["RNA", "WSI"]] +
             [mpl.lines.Line2D([], [], marker="o", ls="", color=SC[s], label=s) for s in SC] +
             [mpl.patches.Patch(color="0.92", label="random-score 95% band")], fontsize=8, frameon=False, ncol=2, loc="lower left")
    a.set_title("A  DL results vs the chance band", loc="left", fontweight="bold")
    for axx, xc, yc, col, xl, yl, ttl in [(ax[1], "PFL_cos", "DL_minus_PFL", "tab:orange", "PFL prognostic alignment (cos, head_hidden)",
                                           "DL − PFL adapted C", "B  DL vs strength of the source prior"),
                                          (ax[2], "probe_scratch_DLrep", "DL", "tab:blue", "Ridge-Cox on one 20-patient episode (DL features)",
                                           "DL adapted C (network)", "C  DL vs a 20-patient Cox fit")]:
        for (mod, t), r_ in w.iterrows():
            axx.plot(r_[xc], r_[yc], MK[mod], color=col, ms=8, mec="k", mew=0.4)
            axx.annotate(f"{mod} {t}", (r_[xc], r_[yc]), fontsize=8, xytext=(4, 2), textcoords="offset points", color="0.3")
        ok_ = w[[xc, yc]].notna().all(1); rho, p = spearmanr(w.loc[ok_, xc], w.loc[ok_, yc])   # runs missing from the W&B export are skipped
        axx.text(0.03, 0.30 if xc == "PFL_cos" else 0.97, f"Spearman ρ={rho:.2f} (p={p:.3f}, n={int(ok_.sum())})", transform=axx.transAxes,
                 fontsize=9, va="bottom" if xc == "PFL_cos" else "top")
        axx.set_xlabel(xl); axx.set_ylabel(yl); axx.set_title(ttl, loc="left", fontweight="bold")
    ax[1].axhline(0, color="0.4", lw=0.7); ax[1].axvline(0, color="0.6", lw=0.5)
    ax[2].plot([0.5, 0.61], [0.5, 0.61], color="0.5", lw=0.7, ls="--")
    return fig


# ============================================================================= 5. MeL vs PFL
def cka_tables(D):
    """
    Section 5.1 — do MeL and PFL learn different representations?

    Linear CKA (sm.linear_cka; invariant to rotation and isotropic scaling) on the patients of each target:
        cka         CKA(PFL, MeL) per modality, target and layer; cka_PFL_DL = CKA(PFL, random init);
                    risk_rho = Spearman between the PFL and MeL risk scores
        cka_to_input CKA(standardised raw input, branch embedding) per strategy: how far each encoder moved away
                    from the input geometry (a random-init encoder roughly preserves it)
    Args:
        D : analysis dictionary returned by load_all (E embeddings, meta patient table, index, splits, perf, ssgsea, P paths).
    Returns (cka, cka_to_input) DataFrames.
    """
    E = D["E"]
    lays = {"RNA": ["rna_emb", "head_hidden", "risk"], "WSI": ["wsi_emb", "head_hidden", "risk"],
            "MM": ["rna_emb", "wsi_emb", "fused", "head_hidden", "risk"]}
    rows = []
    for mod, Ls in lays.items():
        for t in TG:
            m = cohort_mask(D, t)
            rho = spearmanr(E[f"{mod}_PFL"]["emb"]["risk"][m, 0], E[f"{mod}_MeL"]["emb"]["risk"][m, 0])[0]
            for L in Ls:
                Xa = E[f"{mod}_PFL"]["emb"][L][m]
                rows.append(dict(mod=mod, target=short(t), layer=L, cka=sm.linear_cka(Xa, E[f"{mod}_MeL"]["emb"][L][m]),
                                 cka_PFL_DL=sm.linear_cka(Xa, E[f"{mod}_DL"]["emb"][L][m]), risk_rho=rho))
    cka = pd.DataFrame(rows)

    rows = []
    for mod, inp, L in [("RNA", "rna_input", "rna_emb"), ("WSI", "wsi_input", "wsi_emb"), ("MM", "rna_input", "rna_emb"), ("MM", "wsi_input", "wsi_emb")]:
        for t in TG:
            # standardise the raw input within the target before CKA (genes / CONCH features have very different scales)
            m = cohort_mask(D, t); Xi = E["inputs"]["emb"][inp][m].astype(float); Xi = (Xi - Xi.mean(0)) / (Xi.std(0) + 1e-8)
            for st in ["DL", "PFL", "MeL"]:
                rows.append(dict(mod=mod, branch=L, target=short(t), strategy=st, cka_to_input=sm.linear_cka(Xi, E[f"{mod}_{st}"]["emb"][L][m])))
    return cka, pd.DataFrame(rows)


def source_pooled_vs_within(D):
    """
    Section 5.2 — does the pooled source C reward recognising the cohort?

    On all source patients: pooled Harrell C vs within-cohort (stratified) C for every representation, plus a
    'cohort label only' baseline whose risk is the cohort's crude hazard rate events / person-time (exponential
    MLE). That baseline has within-cohort C = 0.5 by construction, so its pooled C is pure between-cohort signal.
    between_cohort_part = pooled_C - within_cohort_C.
    Args:
        D : analysis dictionary returned by load_all (E embeddings, meta patient table, index, splits, perf, ssgsea, P paths).
    Returns DataFrame [model, pooled_C, within_cohort_C, between_cohort_part].
    """
    meta = D["meta"]; m = meta.project_id.isin(SRC).values
    Ts, Es, Cs = meta.time[m].values, meta.event[m].values, meta.project_id[m].values
    # crude cohort hazard rate = events / person-time (exponential MLE); same value for every patient of a cohort
    haz = pd.DataFrame(dict(c=Cs, t=Ts, e=Es)).groupby("c").apply(lambda g: g.e.sum() / g.t.sum(), include_groups=False)
    out = [dict(model="cohort label only (hazard rate)", pooled_C=harrell(Ts, Es, haz.loc[Cs].values), within_cohort_C=0.5)]
    for k in REPS:
        R_ = risk(D, k, m); out.append(dict(model=k, pooled_C=harrell(Ts, Es, R_), within_cohort_C=stratified_c(Ts, Es, R_, Cs)))
    o = pd.DataFrame(out); o["between_cohort_part"] = o.pooled_C - o.within_cohort_C
    return o


def checkpoint_hparams(P, names=tuple(set(CHECKPOINTS.values()))):
    """
    Section 5.3 — hyper-parameters of the selected checkpoints, looked up in the sweep exports.
    Args:
        P     : paths dictionary from default_paths (only P['wandb_sweeps'], the folder of sweep export CSVs, is used).
        names : W&B run names to look up (default: every checkpoint in CHECKPOINTS).
    Returns a DataFrame (rows = hyper-parameter, columns = run name); a lookup, no computation.
    """
    out = {}
    for f in glob.glob(os.path.join(P["wandb_sweeps"], "**", "*.csv"), recursive=True):
        d = pd.read_csv(f)
        if "Name" not in d:
            continue
        for _, r in d[d.Name.isin(names)].iterrows():
            out[r.Name] = r.dropna()
    keys = ["val_metric", "lr", "train.pretrain.optimizer.lr", "train.meta.k_steps_inn", "train.meta.optimizer.inner.lr",
            "train.meta.optimizer.outer.lr", "train.meta.batch_size_out", "train.meta.n_tasks_out", "train.meta.task_sampling_mode",
            "best_iter", "best_val_cindex"]
    return pd.DataFrame({n: {k: s.get(k) for k in keys} for n, s in out.items()})


def _new_ax(ax, figsize):
    """(fig, ax): a new figure of `figsize` if ax is None, otherwise the figure of the given Axes."""
    if ax is None:
        return plt.subplots(figsize=figsize)
    return ax.figure, ax


def plot_mel_vs_pfl_zero_shot(nf, pool, ax=None):
    """
    Zero-shot C of MeL vs PFL on the whole target cohort, one point per modality x target (marker = modality,
    colour = target), with the pooled MeL − PFL difference and its p-value per modality.

    Args:
        nf   : noise-floor table, one row per target x representation (1st output of noise_floor; uses C_full_cohort).
        pool : contrasts pooled over the 5 targets (3rd output of noise_floor; uses mean_dC_full and p).
        ax   : optional Axes to draw into; a new figure if None.
    Returns the matplotlib Figure.
    """
    fig, a = _new_ax(ax, (6.2, 5.0))
    nfi, pl = nf.set_index(["rep", "target"]), pool.set_index("pair")
    for mod in ["RNA", "WSI", "MM"]:
        for t in TG:
            a.plot(nfi.loc[(f"{mod}_PFL", t), "C_full_cohort"], nfi.loc[(f"{mod}_MeL", t), "C_full_cohort"], MK[mod],
                   color=TCOL[t], ms=8, mec="k", mew=0.4)
    a.plot([0.5, 0.7], [0.5, 0.7], color="0.5", lw=0.7, ls="--"); a.set_xlim(0.5, 0.69); a.set_ylim(0.5, 0.69)
    a.set_xlabel("PFL zero-shot C (whole target cohort)"); a.set_ylabel("MeL zero-shot C (whole target cohort)")
    a.text(0.51, 0.68, "\n".join(f"{m}: ΔC={pl.loc[f'{m}_MeL − {m}_PFL', 'mean_dC_full']:+.3f} "
                                 f"(p={pl.loc[f'{m}_MeL − {m}_PFL', 'p']:.1g})" for m in ["RNA", "WSI", "MM"]),
           fontsize=9, va="top")
    a.legend(handles=[mpl.lines.Line2D([], [], marker=MK[m], ls="", color="0.4", label=m) for m in MK] +
                     [mpl.lines.Line2D([], [], marker="o", ls="", color=TCOL[t], label=short(t)) for t in TG],
             fontsize=8, frameon=False, loc="lower right", ncol=2)
    a.set_title("Zero-shot: MeL vs PFL", loc="left", fontweight="bold")
    return fig


def plot_cka_pfl_mel(cka, ax=None):
    """
    Linear CKA(PFL, MeL) on the target patients, per modality and layer: bar = mean over the 5 targets,
    whiskers = min-max over targets.

    Args:
        cka : CKA(PFL, MeL) table (1st output of cka_tables; columns mod, target, layer, cka).
        ax  : optional Axes to draw into; a new figure if None.
    Returns the matplotlib Figure.
    """
    fig, b = _new_ax(ax, (6.2, 5.0))
    lays = {"RNA": ["rna_emb", "head_hidden", "risk"], "WSI": ["wsi_emb", "head_hidden", "risk"],
            "MM": ["rna_emb", "wsi_emb", "fused", "head_hidden", "risk"]}
    nm = {"rna_emb": "rna", "wsi_emb": "wsi", "head_hidden": "head", "risk": "risk", "fused": "fused"}
    xt, xl, xpos = [], [], 0
    for mod, Ls in lays.items():
        x0 = xpos
        for L in Ls:
            g = cka[(cka["mod"] == mod) & (cka.layer == L)].cka
            b.bar(xpos, g.mean(), 0.75, color="yellowgreen" if mod == "RNA" else "0.55", edgecolor="k", lw=0.4)
            b.errorbar(xpos, g.mean(), yerr=[[g.mean() - g.min()], [g.max() - g.mean()]], color="k", lw=0.8, capsize=2)
            xt.append(xpos); xl.append(nm[L]); xpos += 1
        b.text((x0 + xpos - 1) / 2, 1.0, mod, ha="center", va="bottom", fontsize=10, fontweight="bold"); xpos += 0.6
    b.set_xticks(xt); b.set_xticklabels(xl, fontsize=8); b.set_ylim(0, 1.08)
    b.set_ylabel("Linear CKA(PFL, MeL) on target patients")
    b.set_title("Representation similarity PFL vs MeL", loc="left", fontweight="bold")
    return fig


def plot_cka_to_input(cki, ax=None):
    """
    CKA between each branch embedding and its standardised raw input, per strategy (DL = random init, PFL, MeL),
    mean over the 5 targets: how far each encoder moves away from the input geometry.

    Args:
        cki : CKA-to-input table (2nd output of cka_tables; columns mod, branch, target, strategy, cka_to_input).
        ax  : optional Axes to draw into; a new figure if None.
    Returns the matplotlib Figure.
    """
    fig, c = _new_ax(ax, (6.2, 5.0))
    g = cki.groupby(["mod", "branch", "strategy"]).cka_to_input.mean().unstack()[["DL", "PFL", "MeL"]]
    x = np.arange(len(g))
    for j, st in enumerate(["DL", "PFL", "MeL"]):
        c.bar(x + (j - 1) * 0.26, g[st], 0.26, color=SC[st], label=st, edgecolor="k", lw=0.4)
    c.set_xticks(x); c.set_xticklabels([f"{m}\n{b_}" for m, b_ in g.index], fontsize=9); c.set_ylim(0.4, 1.02)
    c.set_ylabel("CKA(embedding, raw input)"); c.legend(fontsize=8, frameon=False, ncol=3, loc="lower left")
    c.set_title("How far each encoder moves from its input", loc="left", fontweight="bold")
    return fig


def plot_adaptation_gain_wandb(D, mdd=0.079, ax=None):
    """
    Adaptation gain (W&B adapted − zero-shot C, mean over splits and episodes) per modality x variant: dots = targets
    (target colours), bar = mean over targets, SD_ep = mean SD over episodes. Grey band = ±mdd, the typical paired
    minimum detectable difference on the test split.

    Args:
        D   : analysis dictionary from load_all (uses D['perf']: delta, adapted_sd_episodes, modality, variant, target).
        mdd : half-width of the grey band (default 0.079, the earlier hard-coded noise_floor summary; pass e.g.
              pr.MDD_test.median() to use the current noise-floor table). None = no band.
        ax  : optional Axes to draw into; a new figure if None.
    Returns the matplotlib Figure.
    """
    fig, d = _new_ax(ax, (6.8, 5.0))
    perf = _perf_one_per_key(D["perf"], "plot_adaptation_gain_wandb").copy(); perf["mod"] = perf.modality.str.split("_").str[0]
    vo = [("RNA", "DL"), ("RNA", "PFL"), ("RNA", "MeL-MIX"), ("WSI", "DL"), ("WSI", "PFL"), ("WSI", "MeL-MIX"),
          ("WSI", "MeL-BC"), ("MM", "DL"), ("MM", "PFL"), ("MM", "MeL-MIX")]
    vo = [v for v in vo if ((perf["mod"] == v[0]) & (perf.variant == v[1])).any()]
    for i, (mod, v) in enumerate(vo):
        g = perf[(perf["mod"] == mod) & (perf.variant == v)]
        d.scatter(np.full(len(g), i) + np.linspace(-0.15, 0.15, len(g)), g.delta, color=[TCOL[t] for t in g.target],
                  s=36, edgecolor="k", lw=0.4, zorder=3)
        d.plot([i - 0.25, i + 0.25], [g.delta.mean()] * 2, color=VCOL[v], lw=3)
        d.text(i, 0.095, f"SD_ep\n{g.adapted_sd_episodes.mean():.3f}", ha="center", fontsize=7)
    d.axhline(0, color="0.4", lw=0.7)
    if mdd is not None:
        d.axhspan(-mdd, mdd, color="0.93", zorder=0)
    d.set_xticks(range(len(vo))); d.set_xticklabels([f"{m}\n" + v.replace("-", "\n") for m, v in vo], fontsize=8)
    d.set_ylim(-0.125, 0.12)
    d.set_ylabel("Adapted − zero-shot C (mean over splits and episodes)")
    d.set_title("Adaptation gain by strategy" + (" (grey: ±paired MDD)" if mdd is not None else ""),
                loc="left", fontweight="bold")
    return fig


def plot_mel_pfl(D, nf, pool, cka, cki, mdd=0.079):
    """
    Figure mel_vs_pfl.png: the four panels above on a 2 x 2 grid (A zero-shot MeL vs PFL, B CKA(PFL, MeL),
    C CKA to input, D adaptation gain). Kept so that existing notebook cells still work; each panel is also
    available on its own (plot_mel_vs_pfl_zero_shot, plot_cka_pfl_mel, plot_cka_to_input, plot_adaptation_gain_wandb).
    """
    fig, ax = plt.subplots(2, 2, figsize=(12.5, 10), gridspec_kw=dict(hspace=0.42, wspace=0.3))
    plot_mel_vs_pfl_zero_shot(nf, pool, ax=ax[0, 0])
    plot_cka_pfl_mel(cka, ax=ax[0, 1])
    plot_cka_to_input(cki, ax=ax[1, 0])
    plot_adaptation_gain_wandb(D, mdd=mdd, ax=ax[1, 1])
    for a, letter in zip(ax.flat, "ABCD"):
        a.set_title(f"{letter}  {a.get_title(loc='left')}", loc="left", fontweight="bold")
    return fig


# ============================================================================= 6. multimodal vs unimodal
def mm_analysis(D):
    """
    Section 6 — what does the multimodal (MM) model add, and which branch drives its risk?

    Per target (whole cohort) and strategy:
        sc   var_wsi / var_rna   total variance (trace of the covariance) of each branch embedding; a much smaller
                                 RNA variance means the concatenation is dominated by the WSI branch (also for DL,
                                 the untrained reference)
        rows C_MM, C_RNA, C_WSI  C of the MM model and of the unimodal models of the same strategy
             C_late_fusion       C of z(r_RNA) + z(r_WSI): equal-weight late fusion, no training
             oracle_w_rna        weight w in {0, .1, ..., 1} maximising C(w z_RNA + (1-w) z_WSI) IN-SAMPLE
                                 (uses target labels: an upper bound, not a method)
             rho_*               Spearman correlations between the risks
             R2_risk_from_*      cross-validated R^2 of predicting the MM risk from one branch embedding with RidgeCV
                                 (5-fold cross_val_predict): how much of the risk is a linear function of that branch
             cka_*               CKA of MM branches vs the unimodal models' embeddings, and of the fused layer
                                 vs each branch
    Args:
        D : analysis dictionary returned by load_all (E embeddings, meta patient table, index, splits, perf, ssgsea, P paths).
    Returns (rows DataFrame, sc DataFrame with var_ratio_wsi_rna).
    """
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import cross_val_predict
    E, meta = D["E"], D["meta"]
    # z-score within the target cohort (uses no labels), so RNA and WSI risks are on the same scale for late fusion
    z = lambda v: (v - v.mean()) / (v.std() + 1e-12)
    rows, sc = [], []
    for t in TG:
        m = cohort_mask(D, t); T, Ev = meta.time[m].values, meta.event[m].values
        for st in ["DL", "PFL", "MeL"]:
            e_ = E[f"MM_{st}"]["emb"]
            # total branch variance = trace of the covariance matrix of the branch embedding
            sc.append(dict(strategy=st, target=short(t), var_wsi=e_["wsi_emb"][m].var(0).sum(), var_rna=e_["rna_emb"][m].var(0).sum()))
            if st == "DL":
                continue
            r_mm, r_rna, r_wsi = e_["risk"][m, 0], risk(D, f"RNA_{st}", m), risk(D, f"WSI_{st}", m)
            r2 = {}
            for br in ["rna_emb", "wsi_emb"]:
                # out-of-fold prediction of the MM risk from one branch -> cross-validated R^2
                pr_ = cross_val_predict(RidgeCV(alphas=np.logspace(-2, 4, 13)), e_[br][m], r_mm, cv=5)
                r2[br] = 1 - ((r_mm - pr_) ** 2).sum() / ((r_mm - r_mm.mean()) ** 2).sum()
            rows.append(dict(target=short(t), strategy=st, C_MM=harrell(T, Ev, r_mm), C_RNA=harrell(T, Ev, r_rna), C_WSI=harrell(T, Ev, r_wsi),
                             C_late_fusion=harrell(T, Ev, z(r_rna) + z(r_wsi)),
                             # in-sample oracle weight (uses target labels): upper bound for late fusion, not a usable method
                             oracle_w_rna=max(np.linspace(0, 1, 11), key=lambda w_: harrell(T, Ev, w_ * z(r_rna) + (1 - w_) * z(r_wsi))),
                             rho_rna_wsi=spearmanr(r_rna, r_wsi)[0], rho_MM_WSI=spearmanr(r_mm, r_wsi)[0], rho_MM_RNA=spearmanr(r_mm, r_rna)[0],
                             R2_risk_from_rna_branch=r2["rna_emb"], R2_risk_from_wsi_branch=r2["wsi_emb"],
                             cka_MMwsi_WSIonly=sm.linear_cka(e_["wsi_emb"][m], E[f"WSI_{st}"]["emb"]["wsi_emb"][m]),
                             cka_MMrna_RNAonly=sm.linear_cka(e_["rna_emb"][m], E[f"RNA_{st}"]["emb"]["rna_emb"][m]),
                             cka_fused_wsi=sm.linear_cka(e_["fused"][m], e_["wsi_emb"][m]), cka_fused_rna=sm.linear_cka(e_["fused"][m], e_["rna_emb"][m])))
    sc = pd.DataFrame(sc); sc["var_ratio_wsi_rna"] = sc.var_wsi / sc.var_rna
    return pd.DataFrame(rows), sc


def plot_mm(D, nf, mmx, sc):
    """
    Figure mm_vs_unimodal.png.
    A: W&B adapted C for all modalities and strategies.
    B: PFL zero-shot C: RNA-only, WSI-only, late fusion, joint MM.
    C: branch variances inside the MM model (log scale), with the R^2 of the risk from each branch.
    D: MM - WSI difference on the whole cohort (patient level) vs on the W&B single split.

    Args:
        D   : analysis dictionary returned by load_all (E embeddings, meta patient table, index, splits, perf, ssgsea, P paths).
        nf  : noise-floor table, one row per target x representation (1st output of noise_floor).
        mmx : per target x strategy table (1st output of mm_analysis).
        sc  : branch-variance table (2nd output of mm_analysis).
    """
    perf = _perf_one_per_key(D["perf"], "plot_mm").copy(); perf["mod"] = perf.modality.str.split("_").str[0]
    perf["st"] = perf.variant.map({"DL": "DL", "PFL": "PFL", "MeL-MIX": "MeL"})
    fig, ax = plt.subplots(2, 2, figsize=(13, 10), gridspec_kw=dict(hspace=0.42, wspace=0.3))
    a = ax[0, 0]
    for i, t in enumerate(TG):
        for k, mod in enumerate(["RNA", "WSI", "MM"]):
            for j, st in enumerate(["DL", "PFL", "MeL"]):
                v = perf[(perf.target == t) & (perf["mod"] == mod) & (perf.st == st)].adapted_mean
                if len(v):
                    a.plot(i + (k - 1) * 0.27 + (j - 1) * 0.07, v.iloc[0], MK[mod], color=SC[st], ms=6, mec="k", mew=0.4)
    a.set_xticks(range(5)); a.set_xticklabels([short(t) for t in TG], fontsize=10); a.axhline(0.5, color="0.4", lw=0.6, ls=":")
    a.set_ylabel("Adapted C (W&B, mean over the runs' splits)")
    a.legend(handles=[mpl.lines.Line2D([], [], marker=MK[m], ls="", color="0.3", label=m) for m in MK] +
             [mpl.lines.Line2D([], [], marker="o", ls="", color=SC[s], label=s) for s in SC], fontsize=8, frameon=False, ncol=2, loc="lower left")
    a.set_title("A  Reported performance, all modalities", loc="left", fontweight="bold")
    b = ax[0, 1]; g = mmx[mmx.strategy == "PFL"].set_index("target").loc[[short(t) for t in TG]]; x = np.arange(5)
    for j, (cn, lb, cc) in enumerate([("C_RNA", "RNA-only", "#9ecae1"), ("C_WSI", "WSI-only", "#fdae6b"), ("C_late_fusion", "late fusion (z-avg)", "0.7"), ("C_MM", "MM joint", "#7a3b00")]):
        b.bar(x + (j - 1.5) * 0.2, g[cn], 0.2, color=cc, label=lb, edgecolor="k", lw=0.3)
    b.set_xticks(x); b.set_xticklabels(g.index, fontsize=10); b.set_ylim(0.5, 0.69); b.set_ylabel("PFL zero-shot C, whole target cohort")
    b.legend(fontsize=8, frameon=False, ncol=2, loc="upper right"); b.set_title("B  Unimodal, late fusion and joint MM (PFL)", loc="left", fontweight="bold")
    c = ax[1, 0]; gs_ = sc.groupby("strategy")[["var_wsi", "var_rna"]].mean().loc[["DL", "PFL", "MeL"]]; x = np.arange(3)
    c.bar(x - 0.18, gs_.var_wsi, 0.36, color="#fdae6b", label="WSI branch", edgecolor="k", lw=0.3)
    c.bar(x + 0.18, gs_.var_rna, 0.36, color="#9ecae1", label="RNA branch", edgecolor="k", lw=0.3)
    for i, st in enumerate(gs_.index):
        c.text(i, gs_.var_wsi[st] * 1.05, f"ratio {gs_.var_wsi[st] / gs_.var_rna[st]:.1f}×", ha="center", fontsize=9)
    r2m = mmx.groupby("strategy")[["R2_risk_from_rna_branch", "R2_risk_from_wsi_branch"]].mean()
    c.text(0.02, 0.97, "\n".join(f"{s}: risk R² from WSI {r2m.loc[s, 'R2_risk_from_wsi_branch']:.2f}, RNA {r2m.loc[s, 'R2_risk_from_rna_branch']:.2f}" for s in ["PFL", "MeL"]),
           transform=c.transAxes, fontsize=9, va="top")
    c.set_yscale("log"); c.set_ylim(1, 600); c.set_xticks(x); c.set_xticklabels(["DL (random init)", "PFL", "MeL"], fontsize=10)
    c.set_ylabel("Total variance of branch embedding (target patients)"); c.legend(fontsize=8, frameon=False, loc="upper right")
    c.set_title("C  Branch variance inside the MM model", loc="left", fontweight="bold")
    d = ax[1, 1]; nfi = nf.set_index(["rep", "target"])
    for st, v in [("PFL", "PFL"), ("MeL", "MeL-MIX")]:
        for t in TG:
            wm = perf[(perf.modality == "MM") & (perf.variant == v) & (perf.target == t)].adapted_mean
            ww = perf[(perf.modality == "WSI_only") & (perf.variant == v) & (perf.target == t)].adapted_mean
            if not (len(wm) and len(ww)):
                continue
            full = nfi.loc[(f"MM_{st}", t), "C_full_cohort"] - nfi.loc[(f"WSI_{st}", t), "C_full_cohort"]
            d.plot(full, wm.iloc[0] - ww.iloc[0], "D", color=TCOL[t], ms=8, mec="k", mew=0.4, alpha=1 if st == "PFL" else 0.55)
            d.annotate(f"{short(t)} {st}", (full, wm.iloc[0] - ww.iloc[0]), fontsize=7.5, xytext=(4, 2), textcoords="offset points", color="0.3")
    d.axhline(0, color="0.4", lw=0.6); d.axvline(0, color="0.4", lw=0.6); d.plot([-0.06, 0.12], [-0.06, 0.12], color="0.6", lw=0.6, ls="--")
    d.set_xlabel("MM − WSI zero-shot C, whole cohort (patient level)"); d.set_ylabel("MM − WSI adapted C, W&B single split")
    d.set_title("D  Single split vs whole cohort: MM − WSI", loc="left", fontweight="bold")
    return fig


# ============================================================================= 7. biology (ssGSEA)
def hallmark_analysis(D, R):
    """
    Section 7 — biological reading with ssGSEA hallmark scores (needs D['ssgsea']).

        prog[h, c]  C(hallmark score used as risk) - 0.5 in cohort c: + adverse, - protective, magnitude = strength
        psim[s, t]  Spearman across hallmarks between the prog profiles of source s and target t
                    (do the same pathways predict outcome in the same direction?)
        ADV / PROT  hallmarks adverse in >= 7/9 sources with mean prog > 0.04 / protective (adverse in <= 2/9)
                    with mean prog < -0.03. Selected on SOURCE labels only.
        axis        per patient: mean within-cohort z-score of ADV minus mean of PROT; a training-free,
                    source-defined signature applied zero-shot to the targets
        hx          per target: C of the axis and of each model's risk; Spearman of each risk with the axis and
                    with every hallmark
        corr        hallmark x model, mean Spearman(risk, hallmark) over targets
        link        Spearman between psim and the input-space single-source transfer C (WSI, RNA) over the
                    9 x 5 source-target pairs: does biological similarity predict transfer?
    Args:
        D : analysis dictionary from load_all; D['ssgsea'] must not be None.
        R : section-2 results returned by representation_diagnostics (ss, probe, transfer). Only the input-space transfer matrices are used.
    Returns dict(HM, prog, psim, ADV, PROT, hx, corr, link).
    """
    gs, meta = D["ssgsea"], D["meta"]
    HM = [c for c in gs.columns if c not in ("sample_id", "project_id", "patient_id")]
    # average the hallmark scores of a patient's RNA samples; align with the patient table
    mg = meta.merge(gs.groupby("patient_id")[HM].mean(), left_on="patient_id", right_index=True, how="left")
    COH = SRC + TG
    # prognostic profile: C - 0.5 of each hallmark score used as a risk, per cohort
    prog = pd.DataFrame({co: {h: harrell(mg.time[mg.project_id == co], mg.event[mg.project_id == co], mg.loc[mg.project_id == co, h]) - 0.5 for h in HM} for co in COH})
    psim = pd.DataFrame({t: {s: spearmanr(prog[s], prog[t])[0] for s in SRC} for t in TG})
    src_frac, src_mean = (prog[SRC] > 0).mean(1), prog[SRC].mean(1)
    # hallmark selection uses SOURCE cohorts only (thresholds fixed a priori, not tuned on targets)
    ADV = src_mean[(src_mean > 0.04) & (src_frac >= 7 / 9)].index.tolist()
    PROT = src_mean[(src_mean < -0.03) & (src_frac <= 2 / 9)].index.tolist()
    # within-cohort z-scores, so the axis is not driven by between-cohort differences in ssGSEA level
    Zs = mg.groupby("project_id")[HM].transform(lambda v: (v - v.mean()) / v.std())
    mg["axis"] = Zs[ADV].mean(1) - (Zs[PROT].mean(1) if PROT else 0)
    rows = []
    for t in TG:
        m = (mg.project_id == t).values; T, Ev = mg.time[m].values, mg.event[m].values
        rows.append(dict(rep="hallmark axis (source-defined)", target=short(t), C_whole=harrell(T, Ev, mg.axis[m].values), rho_axis=1.0))
        for k in ["RNA_PFL", "RNA_MeL", "WSI_PFL", "WSI_MeL", "MM_PFL", "MM_MeL"]:
            r = risk(D, k, m); d = dict(rep=k, target=short(t), C_whole=harrell(T, Ev, r), rho_axis=spearmanr(r, mg.axis[m])[0])
            d.update({h: spearmanr(r, mg.loc[m, h])[0] for h in HM}); rows.append(d)
    hx = pd.DataFrame(rows)
    corr = hx[hx.rep != "hallmark axis (source-defined)"].groupby("rep")[HM].mean().T
    tr_wsi, tr_rna = tmat(R, "inputs__wsi_input").loc[SRC, TG], tmat(R, "inputs__rna_input").loc[SRC, TG]
    # does hallmark prognostic similarity predict input-space single-source transfer (45 source-target pairs)?
    link = dict(rho_wsi=spearmanr(psim.values.ravel(), tr_wsi.values.ravel()), rho_rna=spearmanr(psim.values.ravel(), tr_rna.values.ravel()))
    return dict(HM=HM, prog=prog, psim=psim, ADV=ADV, PROT=PROT, hx=hx, corr=corr, link=link)


def plot_biology(B):
    """
    Figure biology_ssgsea.png.
    A: prognostic direction of the 22 most prognostic hallmarks across cohorts (correlation-clustered rows).
    B: source-target hallmark profile similarity, with its correlation to WSI single-source transfer.
    C: Spearman(model risk, hallmark) for the 16 hallmarks most related to the risks.
    D: whole-cohort zero-shot C of the models vs the training-free hallmark axis.

    Args:
        B : dictionary returned by hallmark_analysis.
    """
    from scipy.cluster.hierarchy import linkage, leaves_list
    prog, psim, top, hx = B["prog"], B["psim"], B["corr"], B["hx"]; COH = SRC + TG
    fig = plt.figure(figsize=(15, 12)); g_ = fig.add_gridspec(2, 2, hspace=0.38, wspace=0.42, width_ratios=[1.25, 1])
    a = fig.add_subplot(g_[0, 0]); H = prog.loc[prog.abs().mean(1).sort_values(ascending=False).index[:22]]
    H = H.iloc[leaves_list(linkage(H.values, "average", metric="correlation"))]
    im = a.imshow(H.values, cmap="RdBu_r", vmin=-0.15, vmax=0.15, aspect="auto")
    a.set_xticks(range(len(COH))); a.set_xticklabels([short(c) for c in COH], rotation=90, fontsize=9); a.set_yticks(range(len(H))); a.set_yticklabels(H.index, fontsize=8.5)
    a.axvline(len(SRC) - 0.5, color="k", lw=1.5)
    fig.colorbar(im, ax=a, fraction=0.035, label="C − 0.5 (score as risk)"); a.set_title("A  Hallmark prognostic direction (sources | targets)", loc="left", fontweight="bold")
    b = fig.add_subplot(g_[0, 1]); P_ = psim.rename(index=short, columns=short)
    im = b.imshow(P_.values, cmap="RdBu_r", vmin=-0.8, vmax=0.8, aspect="auto")
    for (r_, c_), v in np.ndenumerate(P_.values):
        b.text(c_, r_, f"{v:.2f}", ha="center", va="center", fontsize=8.5, color="w" if abs(v) > 0.5 else "k")
    b.set_xticks(range(5)); b.set_xticklabels(P_.columns, fontsize=10); b.set_yticks(range(len(P_))); b.set_yticklabels(P_.index, fontsize=9)
    fig.colorbar(im, ax=b, fraction=0.045, label="Spearman ρ of hallmark prognostic profiles")
    rs_, ps_ = B["link"]["rho_wsi"]
    b.set_title(f"B  Source–target prognostic similarity\n(vs WSI single-source transfer: ρ={rs_:.2f}, p={ps_:.2f})", loc="left", fontweight="bold")
    c = fig.add_subplot(g_[1, 0]); order_r = [r for r in ["RNA_PFL", "RNA_MeL", "MM_PFL", "MM_MeL", "WSI_PFL", "WSI_MeL"] if r in top.columns]
    Hm = top.loc[top.abs().max(1).sort_values(ascending=False).index[:16], order_r]
    im = c.imshow(Hm.values, cmap="PuOr_r", vmin=-0.6, vmax=0.6, aspect="auto")
    for (r_, c_), v in np.ndenumerate(Hm.values):
        c.text(c_, r_, f"{v:.2f}", ha="center", va="center", fontsize=7.5, color="w" if abs(v) > 0.4 else "k")
    c.set_xticks(range(len(order_r))); c.set_xticklabels([o.replace("_", "\n") for o in order_r], fontsize=9); c.set_yticks(range(len(Hm))); c.set_yticklabels(Hm.index, fontsize=8.5)
    fig.colorbar(im, ax=c, fraction=0.035, label="Spearman ρ(model risk, hallmark), mean of 5 targets")
    c.set_title("C  What the zero-shot risk scores encode", loc="left", fontweight="bold")
    d = fig.add_subplot(g_[1, 1]); pv = hx.pivot(index="rep", columns="target", values="C_whole")
    reps_d = [("hallmark axis (source-defined)", "0.6", f"{len(B['ADV']) + len(B['PROT'])}-hallmark axis (no training)"), ("RNA_PFL", "tab:orange", "RNA PFL"),
              ("RNA_MeL", "yellowgreen", "RNA MeL"), ("WSI_PFL", "#a65628", "WSI PFL"), ("MM_PFL", "#4d2600", "MM PFL")]
    for j, (k, cc, lb) in enumerate(reps_d):
        d.bar(np.arange(5) + (j - 2) * 0.16, pv.loc[k, [short(t) for t in TG]], 0.16, color=cc, label=lb, edgecolor="k", lw=0.3)
    d.set_xticks(range(5)); d.set_xticklabels([short(t) for t in TG], fontsize=10); d.set_ylim(0.5, 0.69); d.set_ylabel("Zero-shot C, whole target cohort")
    d.legend(fontsize=8, frameon=False, ncol=2, loc="upper right"); d.set_title("D  Models vs a training-free hallmark axis", loc="left", fontweight="bold")
    return fig


# ============================================================================= 8. Integrated Brier score (IPCW, torchsurv)
def ibs_torchsurv(risk_te, event_te, time_te, risk_cal, event_cal, time_cal, new_time):
    """
    Integrated Brier score of a Cox risk score (same computation as ReptileTrainer._ibs).

    1. Baseline survival S0 by Breslow on the CALIBRATION set (risk_cal, event_cal, time_cal):
       H0(t) = sum_{t_j <= t, event} 1 / sum_{k at risk at t_j} exp(r_k),  S0 = exp(-H0).
    2. Test survival curves S_i(t) = S0(t) ** exp(risk_i) on the grid new_time.
    3. IPCW Brier score (Graf 1999) at each grid time, censoring weights 1/G from the KM of the TEST censoring
       times (torchsurv get_ipcw), then the trapezoidal integral divided by the grid range (BrierScore.integral).
    Lower is better. Returns (IBS, Brier curve over new_time).

    Args:
        risk_te   : risk scores of the test patients.
        event_te  : event indicators of the test patients (bool or 0/1).
        time_te   : follow-up times of the test patients.
        risk_cal  : risk scores of the calibration patients (same model), used for the Breslow baseline.
        event_cal : event indicators of the calibration patients.
        time_cal  : follow-up times of the calibration patients.
        new_time  : time grid where the Brier score is evaluated (same unit as the times: days).
    """
    import torch
    from torchsurv.loss.cox import baseline_survival_function, survival_function_cox
    from torchsurv.metrics.brier_score import BrierScore
    from torchsurv.stats.ipcw import get_ipcw
    f = lambda a, dt=torch.float32: torch.as_tensor(np.asarray(a), dtype=dt)
    r, e, t, nt = f(risk_te), f(event_te, torch.bool), f(time_te), f(new_time)
    # Breslow baseline on the calibration set, then S_i(t) = S0(t) ** exp(risk_i) for the test patients
    surv = survival_function_cox(baseline_survival_function(f(risk_cal), f(event_cal, torch.bool), f(time_cal)), r, nt)
    bs = BrierScore()
    # IPCW weights from the KM of the TEST censoring distribution, at the patients' times and at the grid
    curve = bs(surv, e, t, new_time=nt, weight=get_ipcw(e, t), weight_new_time=get_ipcw(e, t, nt))
    return float(bs.integral()), curve.numpy()


def ibs_table(D, reps=REPS, q=(0.1, 0.8), n_times=50):
    """
    Section 8 — zero-shot IBS (patient level) under three baselines, on EVERY repetition of the runs' protocol
    (D['protocol']: n_reps test splits, n_episodes episodes each), averaged over repetitions as the trainer does.

    Per repetition r (test split S_r, train split Tr_r), the baseline hazard S0 is estimated with Breslow on
        source        all pooled source patients (strictly zero-shot, no target label)
        support       each episode of repetition r (= what the trainer logs as test_ibs_base), IBS averaged
        target_train  the whole train split Tr_r (oracle calibration)
    Grid: n_times points between the q-quantiles of the test follow-up times of S_r.
    Reference: ibs_km = IBS of the null model (all risks 0 -> KM-type curve of Tr_r). IPA = 1 - IBS / ibs_km,
    computed per repetition and then averaged.

    Args:
        D       : analysis dictionary returned by load_all (meta, protocol, embeddings).
        reps    : representations to evaluate (keys of D['E'] with a 'risk' layer).
        q       : (low, high) quantiles of the test follow-up times delimiting the time grid.
        n_times : number of grid points.
    Returns:
        table: one row per (rep, target): n_test (mean), c_harrell (mean over repetitions), ibs_km, ibs_/ipa_<cal>,
               ibs_support_sd (SD over all repetitions x episodes), n_reps
        curves: {(rep, target): dict(grid, km, source, support, target_train)} Brier curves of repetition 0.
    """
    meta = D["meta"]; T_all, E_all = meta.time.values.astype(float), meta.event.values.astype(bool)
    src = meta.project_id.isin(SRC).values
    pos = {p: i for i, p in enumerate(meta.patient_id)}                       # patient id -> embedding row
    rows, curves = [], {}
    for t in TG:
        per = {k: [] for k in reps}
        for r_i, (tr_ids, te_ids, episodes) in enumerate(D["protocol"][t]):
            tr_m, te_m = meta.patient_id.isin(tr_ids).values, meta.patient_id.isin(te_ids).values
            tte, ete = T_all[te_m], E_all[te_m]
            # evaluation grid between the 10th and 80th percentiles of the test follow-up (avoids the sparse tail)
            grid = np.linspace(*np.quantile(tte, q), n_times)
            # null model: risk 0 for everyone -> Breslow = KM-type curve of the train split
            ibs_km, bs_km = ibs_torchsurv(np.zeros(te_m.sum()), ete, tte, np.zeros(tr_m.sum()), E_all[tr_m], T_all[tr_m], grid)
            eps = [np.array([pos[p] for p in ep if p in pos]) for ep in episodes]   # the trainer's episodes -> rows
            for k in reps:
                r = D["E"][k]["emb"]["risk"][:, 0].astype(float)
                row = dict(n_test=int(te_m.sum()), c_harrell=harrell(tte, ete, r[te_m]), ibs_km=ibs_km)
                cv = dict(grid=grid, km=bs_km)
                for cal, sets in {"source": [src], "support": eps, "target_train": [tr_m]}.items():
                    res = [ibs_torchsurv(r[te_m], ete, tte, r[m], E_all[m], T_all[m], grid) for m in sets]
                    ibs = np.array([x[0] for x in res])
                    row[f"ibs_{cal}"], row[f"ipa_{cal}"] = ibs.mean(), 1 - ibs.mean() / ibs_km
                    if cal == "support":
                        row["_support_all"] = ibs
                    cv[cal] = np.mean([x[1] for x in res], axis=0)
                if r_i == 0:
                    curves[(k, short(t))] = cv
                per[k].append(row)
        for k in reps:
            df = pd.DataFrame(per[k]); allsup = np.concatenate(df.pop("_support_all").values)
            rows.append(dict(rep=k, target=short(t), n_reps=len(df), **df.mean().to_dict(), ibs_support_sd=float(allsup.std())))
    tab = pd.DataFrame(rows)
    tab["n_test"] = tab.n_test.round(1)
    return tab, curves


def plot_ibs(tab, curves, example=("MM_PFL", "BRCA")):
    """
    Figure ibs_calibration.png.
    A: IPA by baseline calibration for the trained models (values below -0.6 drawn as triangles + range).
    B: Brier curves of one example (default MM PFL on BRCA) under the KM null and the three baselines.
    C: Harrell C vs oracle-calibrated IPA (discrimination vs overall accuracy).

    Args:
        tab     : table returned by ibs_table.
        curves  : Brier curves returned by ibs_table.
        example : (representation, short target name) shown in panel B, e.g. ('MM_PFL', 'BRCA').
    """
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.2), gridspec_kw=dict(wspace=0.3))
    b = ax[0]; tr = tab[~tab.rep.str.contains("DL")]; cals = ["source", "support", "target_train"]; ylo = -0.6
    for i, cal in enumerate(cals):
        for j, t in enumerate(TG):
            v = tr[tr.target == short(t)][f"ipa_{cal}"].values; low = v < ylo
            b.scatter(np.full((~low).sum(), i) + (j - 2) * 0.09, v[~low], color=TCOL[t], s=30, edgecolor="k", lw=0.3,
                      label=short(t) if i == 0 else None, zorder=3)
            if low.any():                                  # off-scale values: triangles on the lower edge + range
                b.scatter(np.full(low.sum(), i) + (j - 2) * 0.09, np.full(low.sum(), ylo + 0.02), marker="v", color=TCOL[t],
                          s=40, edgecolor="k", lw=0.3, zorder=3)
                b.text(i + (j - 2) * 0.09 + 0.05, ylo + 0.06, f"{short(t)}: {v[low].max():.1f}…{v[low].min():.1f}", fontsize=7.5, color=TCOL[t])
        b.plot([i - 0.3, i + 0.3], [tr[f"ipa_{cal}"].median()] * 2, color="k", lw=2)
    b.set_ylim(ylo, max(0.25, tr[[f"ipa_{c}" for c in cals]].max().max() + 0.05)); b.axhline(0, color="0.4", lw=0.7)
    b.set_xticks(range(3)); b.set_xticklabels(["source\n(zero-shot)", "support\n(20-pt episodes)", "target train\n(oracle)"])
    b.set_ylabel("IPA = 1 − IBS / IBS(target KM)"); b.legend(fontsize=8, frameon=False, ncol=5, loc="upper center")
    b.set_title("A  IPA by baseline calibration (PFL+MeL)", loc="left", fontweight="bold")
    c = ax[1]; cv = curves[example]; yrs = cv["grid"] / 365.25
    for key, col, lab in [("km", "0.4", "KM null (target train)"), ("source", "tab:red", "Breslow: source"),
                          ("support", "tab:purple", "Breslow: support (mean)"), ("target_train", "tab:green", "Breslow: target train")]:
        c.plot(yrs, cv[key], color=col, lw=1.5 if key == "km" else 2, ls="--" if key == "km" else "-", label=lab)
    c.set_xlabel("Years"); c.set_ylabel("IPCW Brier score"); c.legend(fontsize=8, frameon=False)
    c.set_title(f"B  Brier curves: {example[0].replace('_', ' ')} on {example[1]}", loc="left", fontweight="bold")
    d = ax[2]
    for _, r_ in tr.iterrows():
        mod, st = r_.rep.split("_")
        d.plot(r_.c_harrell, r_.ipa_target_train, MK[mod], color=SC[st], ms=7, mec="k", mew=0.4)
        d.annotate(r_.target, (r_.c_harrell, r_.ipa_target_train), fontsize=7, xytext=(3, 2), textcoords="offset points", color="0.35")
    rho, p = spearmanr(tr.c_harrell, tr.ipa_target_train)
    d.axhline(0, color="0.4", lw=0.7); d.text(0.03, 0.97, f"Spearman ρ={rho:.2f} (p={p:.1g})", transform=d.transAxes, fontsize=9, va="top")
    d.set_xlabel("Harrell C (patient level)"); d.set_ylabel("IPA (oracle calibration)")
    d.legend(handles=[mpl.lines.Line2D([], [], marker=MK[m], ls="", color="0.3", label=m) for m in MK] +
             [mpl.lines.Line2D([], [], marker="o", ls="", color=SC[s], label=s) for s in ["PFL", "MeL"]], fontsize=8, frameon=False, loc="lower right", ncol=2)
    d.set_title("C  Discrimination vs overall accuracy", loc="left", fontweight="bold")
    return fig


# ============================================================================= 9. paired bootstrap CI of the adaptation gain
def run_labels(run_dir):
    """
    Modality / strategy labels of one trainer run folder, read from its metadata.json and configs/*_config.yaml
    (same rules as camel.utils.collect_adaptation_results and load_wandb_perf).

    Args:
        run_dir : run folder (the parent of results/).
    Returns:
        dict with modality (RNA / WSI / MM / MMcontr), base_modality (RNA / WSI / MM: the input modalities),
        strategy (DL / PFL / MeL / PFL+MeL), variant (DL / PFL / MeL-MIX / MeL-BC / PFL+MeL, + ' (contrastive)'),
        contrastive (bool) and rep = '<modality>_<strategy>' (the REPS naming, e.g. 'MM_PFL', 'MMcontr_PFL');
        {} if the run has no metadata.json.
        A multimodal run is contrastive if train.loss.lambda_cos > 0 or its folder belongs to the MM_Contrastive model
        (basename '<model>_target_<target>'); it then gets modality 'MMcontr', so that modality, strategy and rep
        always agree and (modality, strategy) never merges the Cox-only and the contrastive model.
    """
    import yaml
    f_meta = os.path.join(run_dir, "metadata.json")
    if not os.path.exists(f_meta):
        return {}
    meta = json.load(open(f_meta))
    cfgs = sorted(glob.glob(os.path.join(run_dir, "configs", "*_config.yaml")))
    cfg = yaml.safe_load(open(cfgs[0])) if cfgs else {}
    mods = set(cfg.get("modalities") or [])
    mod = "MM" if mods >= {"rna", "wsi"} else ("RNA" if mods == {"rna"} else "WSI" if mods == {"wsi"} else None)
    lm = meta.get("learning_method")
    strategy = {"direct": "DL", "pretrain": "PFL", "meta": "MeL", "pretrain_meta": "PFL+MeL"}.get(lm, lm)
    sampling = (cfg.get("cohorts") or {}).get("cohort_sampling_mode")
    variant = ("MeL-BC" if sampling == "by_cohort" else "MeL-MIX") if strategy == "MeL" else strategy
    lam = float(((cfg.get("train") or {}).get("loss") or {}).get("lambda_cos", 0.0) or 0.0)
    contrastive = mod == "MM" and (lam > 0 or "MM_Contrastive" in str(run_dir))
    label = "MMcontr" if contrastive else mod
    return {"modality": label, "base_modality": mod, "strategy": strategy,
            "variant": variant + (" (contrastive)" if contrastive else ""), "contrastive": contrastive,
            "rep": f"{label}_{strategy}" if label and strategy else None}


def _check_run_labels(out, where="adaptation_delta_ci"):
    """
    Make modality / strategy agree with rep (a label_fn may override rep only, e.g. rep 'MMcontr_PFL' with
    modality 'MM'), so that tables keyed on (modality, strategy) never merge the Cox-only and the contrastive model.
    Then warn if several runs share (rep, variant, cohort, adaptation_method, level): reruns that fig1_table would
    reject later (variant is part of the key because WSI MeL-BC and MeL-MIX share the rep 'WSI_MeL').
    """
    out = out.copy()
    if "rep" not in out or out.empty:
        return out
    ok = out.rep.notna() & out.rep.astype(str).str.contains("_")
    mod_rep = out.loc[ok, "rep"].astype(str).str.split("_", n=1).str[0]
    strat_rep = out.loc[ok, "rep"].astype(str).str.split("_", n=1).str[1]
    if "modality" in out:
        changed = out.loc[ok, "modality"].astype(str) != mod_rep
        if changed.any():
            pairs = sorted(set(zip(out.loc[ok][changed].modality.astype(str), out.loc[ok][changed].rep.astype(str))))
            warnings.warn(f"{where}: modality set from rep for {int(changed.sum())} row(s): {pairs}")
    out.loc[ok, "modality"] = mod_rep
    out.loc[ok, "strategy"] = strat_rep
    key = [c for c in ("rep", "variant", "cohort", "adaptation_method", "level") if c in out]
    dup = out[out.duplicated(key, keep=False)]
    if len(dup):
        warnings.warn(f"{where}: several runs share {key} (filter with variant= / contrastive= before tabulating):\n"
                      + dup[key + ["run"]].sort_values(key).to_string(index=False))
    return out


# (level -> keys of test_results.pkl written by paired_bootstrap.summary_keys) used when recompute=False
_STORED = {"slide": dict(d="test_delta", b="test_metric_base", a="test_metric_mean"),
           "patient": dict(d="test_delta_pt", b="test_c_pt_base", a="test_c_pt_mean")}


def _row_from_stored(s, level):
    """adaptation_delta_ci row (bootstrap columns) from the keys stored in test_results.pkl; None if any is missing."""
    k = _STORED[level]; d, b, a = k["d"], k["b"], k["a"]
    need = [d, f"{d}_ci_lo", f"{d}_ci_pe_lo", f"{d}_ci_per_rep", f"{b}_ci_lo", f"{b}_ci_per_rep",
            f"{a}_ci_lo", f"{a}_ci_pe_lo", f"{a}_ci_per_rep", "test_delta_n_boot"]
    if any(x not in s for x in need):
        return None
    if level == "slide":
        base_rep, ad = np.asarray(s["test_metric_base_per_rep"]), np.asarray(s["raw_test_metrics"])
    else:
        base_rep, ad = np.asarray(s["test_c_pt_base_per_rep"]), np.asarray(s["raw_test_c_pt"])
    ci_b_rep, ci_a_rep = np.asarray(s[f"{b}_ci_per_rep"]), np.asarray(s[f"{a}_ci_per_rep"])
    return {"n_reps": ad.shape[0], "n_episodes": ad.shape[1], "n_boot": s["test_delta_n_boot"], "source": "stored",
            "c_base": float(base_rep.mean()), "c_adapted": float(ad.mean()), "delta": s[d],
            "ci_lo": s[f"{d}_ci_lo"], "ci_hi": s[f"{d}_ci_hi"], "ci_pe_lo": s[f"{d}_ci_pe_lo"], "ci_pe_hi": s[f"{d}_ci_pe_hi"],
            "se": s[f"{d}_se"], "se_pe": s.get(f"{d}_se_pe", np.nan), "p": s[f"{d}_p"],
            "n_episodes_ci_above0": s[f"{d}_n_episodes_ci_above0"], "n_episodes_ci_below0": s[f"{d}_n_episodes_ci_below0"],
            "delta_per_rep": np.round(s[f"{d}_per_rep"], 4).tolist(), "ci_per_rep": np.round(s[f"{d}_ci_per_rep"], 4).tolist(),
            "c_base_ci_lo": s[f"{b}_ci_lo"], "c_base_ci_hi": s[f"{b}_ci_hi"], "c_base_se": s[f"{b}_se"],
            "c_adapted_ci_lo": s[f"{a}_ci_lo"], "c_adapted_ci_hi": s[f"{a}_ci_hi"], "c_adapted_se": s[f"{a}_se"],
            "c_adapted_ci_pe_lo": s[f"{a}_ci_pe_lo"], "c_adapted_ci_pe_hi": s[f"{a}_ci_pe_hi"],
            "c_adapted_se_pe": s.get(f"{a}_se_pe", np.nan),
            "c_base_rep0": float(base_rep[0]), "c_base_rep0_ci_lo": ci_b_rep[0, 0], "c_base_rep0_ci_hi": ci_b_rep[0, 1],
            "c_adapted_rep0": float(ad[0].mean()), "c_adapted_rep0_ci_lo": ci_a_rep[0, 0], "c_adapted_rep0_ci_hi": ci_a_rep[0, 1],
            **_ibs_cols_stored(s, "test_ibs" if level == "slide" else "test_ibs_pt")}


def _ibs_cols_stored(s, pre):
    """IBS columns of adaptation_delta_ci from the test_results.pkl keys written by paired_bootstrap.summary_keys."""
    cols = _ibs_cols(None)
    if f"{pre}_delta_ci_lo" not in s:
        return cols
    src = {"ibs_base": f"{pre}_base", "ibs_base_ci_lo": f"{pre}_base_ci_lo", "ibs_base_ci_hi": f"{pre}_base_ci_hi",
           "ibs_base_se": f"{pre}_base_se", "ibs_adapted": f"{pre}_mean", "ibs_adapted_ci_lo": f"{pre}_mean_ci_lo",
           "ibs_adapted_ci_hi": f"{pre}_mean_ci_hi", "ibs_adapted_se": f"{pre}_mean_se",
           "ibs_adapted_se_pe": f"{pre}_mean_se_pe", "ibs_adapted_ci_pe_lo": f"{pre}_mean_ci_pe_lo", "ibs_adapted_ci_pe_hi": f"{pre}_mean_ci_pe_hi",
           "ibs_delta": f"{pre}_delta", "ibs_ci_lo": f"{pre}_delta_ci_lo", "ibs_ci_hi": f"{pre}_delta_ci_hi",
           "ibs_ci_pe_lo": f"{pre}_delta_ci_pe_lo", "ibs_ci_pe_hi": f"{pre}_delta_ci_pe_hi", "ibs_se": f"{pre}_delta_se",
           "ibs_se_pe": f"{pre}_delta_se_pe",
           "ibs_p": f"{pre}_delta_p", "ibs_n_episodes_ci_below0": f"{pre}_delta_n_episodes_ci_below0",
           "ibs_n_episodes_ci_above0": f"{pre}_delta_n_episodes_ci_above0"}
    return {k: s.get(v, np.nan) for k, v in src.items()}


def _stored_replicates(pred_file, preds, n_boot, seed, levels):
    """The run's bootstrap_replicates_B<n_boot>_seed<seed>.npz (next to test_predictions.pkl) if it exists, holds every
    requested level and was made from these predictions (same test-row fingerprint) and, if the predictions carry the
    episodes' calibration rows, contains the IBS; otherwise None."""
    from camel.training.paired_bootstrap import has_calibration, load_replicates, replicates_filename, rows_fingerprint
    f = os.path.join(os.path.dirname(pred_file), replicates_filename(n_boot, seed))
    if not os.path.exists(f):
        return None
    raw = load_replicates(f)
    if has_calibration(preds) and not raw.get("ibs", False):
        warnings.warn(f"{f}: has no IBS although the predictions have the episodes' calibration rows; recomputing "
                      "(or run camel.utils.backfill_bootstrap_replicates, which now adds the IBS)")
        return None
    if any(lv not in raw["levels"] or raw[lv]["fingerprint"] != rows_fingerprint(preds, lv, n_boot, seed) for lv in levels):
        warnings.warn(f"{f}: does not match the current predictions (re-evaluated run?); recomputing")
        return None
    return raw


def _row_from_boot(r, n_boot, source="recomputed"):
    """adaptation_delta_ci row (bootstrap columns) from one level of paired_bootstrap_adaptation()."""
    return {"n_reps": r["c_adapted"].shape[0], "n_episodes": r["c_adapted"].shape[1], "n_boot": n_boot, "source": source,
            "c_base": r["c_base"].mean(), "c_adapted": r["c_adapted"].mean(), "delta": r["delta"],
            "ci_lo": r["ci"][0], "ci_hi": r["ci"][1], "ci_pe_lo": r["ci_pe"][0], "ci_pe_hi": r["ci_pe"][1],
            "se": r["se"], "se_pe": r["se_pe"], "p": r["p"], "n_episodes_ci_above0": r["n_episodes_ci_above0"],
            "n_episodes_ci_below0": r["n_episodes_ci_below0"],
            "delta_per_rep": np.round(r["delta_rep"], 4).tolist(), "ci_per_rep": np.round(r["ci_rep"], 4).tolist(),
            "c_base_ci_lo": r["ci_c_base"][0], "c_base_ci_hi": r["ci_c_base"][1], "c_base_se": r["se_c_base"],
            "c_adapted_ci_lo": r["ci_c_adapted"][0], "c_adapted_ci_hi": r["ci_c_adapted"][1], "c_adapted_se": r["se_c_adapted"],
            "c_adapted_ci_pe_lo": r["ci_c_adapted_pe"][0], "c_adapted_ci_pe_hi": r["ci_c_adapted_pe"][1],
            "c_adapted_se_pe": r.get("se_c_adapted_pe", np.nan),
            "c_base_rep0": r["c_base"][0], "c_base_rep0_ci_lo": r["ci_c_base_rep"][0, 0], "c_base_rep0_ci_hi": r["ci_c_base_rep"][0, 1],
            "c_adapted_rep0": r["c_adapted"][0].mean(),
            "c_adapted_rep0_ci_lo": r["ci_c_adapted_rep"][0, 0], "c_adapted_rep0_ci_hi": r["ci_c_adapted_rep"][0, 1],
            **_ibs_cols(r.get("ibs"))}


def _ibs_cols(ri):
    """IBS columns of adaptation_delta_ci from paired_bootstrap.summarise_ibs() output (NaN without calibration rows).
    Δ = IBS_adapted − IBS_base (< 0 = adaptation improves the predicted survival curves)."""
    keys = ["ibs_base", "ibs_base_ci_lo", "ibs_base_ci_hi", "ibs_base_se", "ibs_adapted", "ibs_adapted_ci_lo", "ibs_adapted_ci_hi",
            "ibs_adapted_se", "ibs_adapted_ci_pe_lo", "ibs_adapted_ci_pe_hi", "ibs_adapted_se_pe", "ibs_delta", "ibs_ci_lo", "ibs_ci_hi",
            "ibs_ci_pe_lo", "ibs_ci_pe_hi", "ibs_se", "ibs_se_pe", "ibs_p", "ibs_n_episodes_ci_below0", "ibs_n_episodes_ci_above0"]
    if ri is None:
        return dict.fromkeys(keys, np.nan)
    return dict(zip(keys, [ri["ibs_base"].mean(), *ri["ci_ibs_base"], ri["se_ibs_base"], ri["ibs_adapted"].mean(),
                           *ri["ci_ibs_adapted"], ri["se_ibs_adapted"], *ri["ci_ibs_adapted_pe"],
                           ri.get("se_ibs_adapted_pe", np.nan), ri["delta"], *ri["ci"],
                           *ri["ci_pe"], ri["se"], ri["se_pe"], ri["p"], ri["n_episodes_ci_below0"], ri["n_episodes_ci_above0"]]))


def adaptation_delta_ci(runs_root, n_boot=1000, alpha=0.05, seed=0, label_fn=None, pattern="**/results/test_predictions.pkl",
                        recompute=True, n_null=1000, null_adapted=False, load_only=False):
    """
    Sections 1 and 9 — bootstrap CIs of the zero-shot C, the adapted C and the adaptation gain Δ = C_adapted − C_base
    for every adaptation run, from the trainer's own outputs.

    Reads the per-row test predictions written by ReptileTrainer._fixed_split_test (results/test_predictions.pkl:
    one dict per repetition with pids, time, event, base risk and the (n_episodes, n_rows) adapted risks) and the
    trainer's paired bootstrap (camel.training.paired_bootstrap.paired_bootstrap_adaptation): test PATIENTS are
    resampled jointly for the base and every adapted model (one shared multinomial draw over the union of the
    repetitions' test patients); Δ and the absolute C of both models are recomputed on each resample and the
    percentile intervals reported. The slide-level point estimates equal the trainer's test_metric_* exactly.

    Args:
        runs_root : folder searched recursively for test_predictions.pkl (e.g. the experiments/FixedCohorts tree).
        n_boot    : bootstrap resamples B when recomputing (p-value resolution 2/B).
        alpha     : 1 − confidence level.
        seed      : bootstrap seed when recomputing (also seeds the permutation null).
        label_fn  : optional f(run_dir) -> dict of extra columns; merged over run_labels(run_dir)
                    (modality, strategy, variant, contrastive, rep) and run (path relative to runs_root).
        pattern   : glob pattern (relative to runs_root) of the prediction files.
        recompute : True  -> every run with the same B / seed (n_boot, seed): its per-resample values are READ from
                             results/bootstrap_replicates_B<n_boot>_seed<seed>.npz when that file exists and matches
                             the predictions (written by the trainer or camel.utils.backfill_bootstrap_replicates;
                             identical to recomputing), otherwise computed from test_predictions.pkl;
                    False -> as True, but before computing, fall back to the intervals stored by the trainer in
                             test_results.pkl (its own adaptation.bootstrap B / seed, see column n_boot).
                    Column source: 'replicates' (read), 'stored' (test_results.pkl keys) or 'recomputed'.
        load_only : True -> never run the bootstrap: only runs with a matching replicate file
                    (bootstrap_replicates_B<n_boot>_seed<seed>.npz) are returned; the others are listed in a warning
                    and in tab.attrs["missing_replicates"] (create their files with
                    camel.utils.backfill_bootstrap_replicates). recompute is then ignored.
        n_null    : permutations of each model's chance band (paired_bootstrap.permutation_null: the model's own risks
                    kept, outcomes permuted across the test patients); 0 = skip. Computed once per distinct set of base
                    predictions (runs of the same checkpoint with different adaptation methods share it).
        null_adapted : also the chance band of the adapted C (mean over episodes; E times slower).
    Returns:
        DataFrame, one row per (run, level ∈ {slide, patient}) with labels, cohort, adaptation_method, n_reps,
        n_episodes, n_boot, source, and
          Δ          : delta, ci_lo/ci_hi (patients resampled), ci_pe_lo/ci_pe_hi (patients + episodes), se, se_pe, p,
                       n_episodes_ci_above0/below0, delta_per_rep, ci_per_rep;
          absolute C : c_base, c_base_ci_lo/hi, c_base_se, c_adapted, c_adapted_ci_lo/hi, c_adapted_se,
                       c_adapted_ci_pe_lo/hi, c_adapted_se_pe (episodes resampled)
                       [grand mean over repetitions — the W&B test_metric_* scope],
                       c_base_rep0(_ci_lo/hi), c_adapted_rep0(_ci_lo/hi)  [first repetition = seed-333 split];
          IBS        : ibs_base(_ci_lo/hi, _se), ibs_adapted(_ci_lo/hi, _se, _ci_pe_lo/hi), ibs_delta, ibs_ci_lo/hi,
                       ibs_ci_pe_lo/hi, ibs_se, ibs_se_pe, ibs_p, ibs_n_episodes_ci_below0/above0 — integrated Brier score on the
                       same resamples, Δ = IBS_adapted − IBS_base (< 0 = better); NaN for runs whose predictions have no
                       episode calibration rows (evaluated before the trainer saved them);
          chance     : null_lo/null_hi (base model, mean over repetitions), null_rep0_lo/null_rep0_hi (first repetition),
                       null_adapted_lo/hi, null_adapted_rep0_lo/hi (if null_adapted);
          pred_path  : path of the run's test_predictions.pkl (used by paired_contrasts).
    """
    import hashlib
    from camel.training.paired_bootstrap import paired_bootstrap_adaptation, permutation_null, summarise_replicates
    rows, null_cache, missing = [], {}, []

    def _null(preds, which):
        """Chance band of one model, cached on the content of its predictions."""
        h = hashlib.md5()
        for p in preds:
            for x in (np.asarray(p["pids"]).astype(str), p["time"], p["event"], p[which]):
                h.update(np.ascontiguousarray(np.asarray(x)).tobytes())
        key = (which, h.hexdigest())
        if key not in null_cache:
            null_cache[key] = permutation_null(preds, which, n_perm=n_null, alpha=alpha, seed=seed)
        return null_cache[key]
    for f in sorted(glob.glob(os.path.join(runs_root, pattern), recursive=True)):
        run_dir = os.path.dirname(os.path.dirname(f))
        preds = pd.read_pickle(f)
        s, info = {}, {}
        tr = os.path.join(os.path.dirname(f), "test_results.pkl")
        if os.path.exists(tr):
            s = pd.read_pickle(tr)
            info = {"cohort": s.get("cohort_test"), "adaptation_method": s.get("adaptation_method")}
        lab = {"run": os.path.relpath(run_dir, runs_root), **run_labels(run_dir), **(label_fn(run_dir) if label_fn else {})}
        raw = _stored_replicates(f, preds, n_boot, seed, ("slide", "patient"))
        if raw is None and load_only:
            missing.append(lab["run"]); continue
        stored = {lv: _row_from_stored(s, lv) for lv in ("slide", "patient")} if (raw is None and not recompute) else {}
        if raw is not None:                                  # per-resample values on disk: no C-index computed
            res = summarise_replicates(raw, alpha=alpha)
            stored = {lv: _row_from_boot(res[lv], n_boot, source="replicates") for lv in ("slide", "patient")}
        elif recompute or any(v is None for v in stored.values()):
            res = paired_bootstrap_adaptation(preds, n_boot=n_boot, alpha=alpha, seed=seed)
            stored = {lv: _row_from_boot(res[lv], n_boot) for lv in ("slide", "patient")}
        nulls = {w: _null(preds, w) for w in (("base", "adapted") if null_adapted else ("base",))} if n_null else {}
        for level in ("slide", "patient"):
            null = {}
            for w, pre in (("base", "null"), ("adapted", "null_adapted")):
                if w in nulls:
                    nl = nulls[w][level]
                    null.update({f"{pre}_lo": nl["lo"], f"{pre}_hi": nl["hi"],
                                 f"{pre}_rep0_lo": nl["lo_rep0"], f"{pre}_rep0_hi": nl["hi_rep0"]})
            rows.append({**lab, **info, "level": level, **stored[level], **null, "pred_path": f})
    hint = (f"python -m camel.utils.backfill_bootstrap_replicates {runs_root} --pattern '{pattern}' "
            f"--n_boot {n_boot} --seed {seed}")
    if missing:
        warnings.warn(f"{len(missing)} run(s) without bootstrap_replicates_B{n_boot}_seed{seed}.npz were left out "
                      f"(load_only=True); create the files with:\n  {hint}\n" + "\n".join(f"  {m}" for m in missing))
    if not rows:
        raise FileNotFoundError(f"no usable run under {runs_root} for {pattern}" +
                                (f": none has a replicate file; run\n  {hint}" if missing else ""))
    out = _check_run_labels(pd.DataFrame(rows))
    out.attrs["missing_replicates"] = missing
    return out


def plot_adaptation_ci(tab, level="slide", label_col="run", mdd=None):
    """
    Section 9 figure — forest plot of Δ = C_adapted − C_base per run, one panel per target cohort.

    Dark bar = 95 % CI with patients resampled (this set of episodes); light bar = patients + episodes resampled
    (expected gain of a random episode). Filled marker = CI excludes 0.

    Args:
        tab       : output of adaptation_delta_ci.
        level     : 'slide' (trainer metric) or 'patient' (mean risk per patient).
        label_col : column used as the row label.
        mdd       : optional minimum detectable difference drawn as a grey band ±mdd (e.g. noise_floor MDD_test).
    Returns:
        matplotlib Figure.
    """
    t = tab[tab.level == level]
    cohorts = sorted(t.cohort.dropna().unique()) or [None]
    fig, axes = plt.subplots(1, len(cohorts), figsize=(3.6 * len(cohorts), 0.35 * t.groupby("cohort").size().max() + 1.4),
                             sharex=True, squeeze=False)
    for ax, c in zip(axes[0], cohorts):
        g = t[t.cohort == c] if c is not None else t
        g = g.sort_values("delta").reset_index(drop=True)
        y = np.arange(len(g))
        if mdd:
            ax.axvspan(-mdd, mdd, color="0.92", zorder=0)
        ax.axvline(0, color="0.4", lw=0.8)
        ax.hlines(y, g.ci_pe_lo, g.ci_pe_hi, color="0.75", lw=3, zorder=1)
        ax.hlines(y, g.ci_lo, g.ci_hi, color="0.2", lw=1.4, zorder=2)
        sig = (g.ci_lo > 0) | (g.ci_hi < 0)
        ax.scatter(g.delta, y, s=22, zorder=3, facecolor=np.where(sig, "0.1", "white"), edgecolor="0.1")
        ax.set_yticks(y); ax.set_yticklabels(g[label_col], fontsize=7)
        ax.set_title(short(c) if c else "", loc="left", fontweight="bold")
        ax.set_xlabel("Δ C (adapted − base)")
    fig.tight_layout()
    return fig




MAIN_STRATEGY = {"DL": "DL", "PFL": "PFL", "MeL": "MeL"}
MAIN_MODALITY = {"RNA": "RNA", "WSI": "WSI", "MM": "WSI+RNA", "MMcontr": "WSI+RNA contr."}
WANDB_MODALITY = {"RNA": "RNA_only", "WSI": "WSI_only", "MM": "MM", "MMcontr": "MM"}


ADAPT_METHOD_ORDER = ("head", "full", "lp_ft", "llrd", "lora", "finetune", "meta")   # row order of multi-method tables


MAIN_MCOL = {"head": "#7B3294", "full": "#E08214", "meta": "#1B7837"}   # = adapt_strategies.MCOL
MAIN_MMK = {"head": "o", "full": "s", "meta": "^"}                       # = adapt_strategies.MMK
ADAPT_METHOD_NAME = {"head": "head", "full": "full", "meta": "K-step"}  # display names = adapt_strategies.METHOD_NAME


def main_results_table(tab, perf=None, level="slide", adaptation_method=None, reps=REPS, alpha=0.05,
                       common_targets=True, by_target=False, target_pooled=None, **filters):
    """
    Main results table, for the combined table of every adaptation method (adapt_strategies.load_method_runs) or for a
    single-method table (adaptation_delta_ci on one experiment folder).

    adaptation_method:
        str           -> that method only (one row per rep; previous behaviour).
        None          -> every method present in `tab` (a single-method tab behaves as before).
        list / tuple  -> those methods, in that order.
    With several methods: one row per (rep, method), column adaptation_method, rows ordered rep x ADAPT_METHOD_ORDER.
        common_targets=True -> every method of a rep is pooled over the targets that ALL its methods have (same rule
                               as adapt_strategies.method_summary), so the zero-shot columns are identical across the
                               methods of a rep (checked: warning otherwise) and adapted C / ΔC are comparable.
                               With by_target=True this also restricts the per-target rows to those targets.
        common_targets=False -> each method over its own targets.
        `perf` (W&B IBS fallback) is ignored: load_wandb_perf keeps one run per (modality, variant, target) without
        recording its adaptation method, so its IBS cannot be attributed to a method.
    by_target:
        False -> one row per (rep[, method]), pooled over targets (column target = 'pooled').
        True  -> in addition, one row per (rep[, method], target) BEFORE the pooled row of that (rep, method);
                 column target = short cohort name ('BRCA', ...) or 'pooled'. Per-target intervals are the runs'
                 bootstrap percentile CIs (c_base_ci_*, c_adapted_ci_*, ci_*, ci_pe_*, ibs_ci_*); pooled rows keep
                 the normal interval of _pool_rows. Plot with plot_main_results_by_target, format with
                 format_main_results (adds a Target column).
    target_pooled: alias kept for old calls; target_pooled=False == by_target=True (overrides by_target if given).
    Method differences: use adapt_strategies.method_contrasts (paired), not overlapping CIs in this table.
    """
    if target_pooled is not None:
        by_target = not target_pooled
    present = set(tab.adaptation_method.dropna())
    if isinstance(adaptation_method, str):
        methods = [adaptation_method]
    elif adaptation_method is None:
        methods = [m for m in ADAPT_METHOD_ORDER if m in present] + sorted(present - set(ADAPT_METHOD_ORDER))
    else:
        methods = list(adaptation_method)
    unknown = [m for m in methods if m not in present]
    if unknown:
        raise ValueError(f"adaptation_method {unknown} not in tab (present: {sorted(present)})")
    if len(methods) == 1:
        return _main_results_one_method(tab, perf, level, methods[0], reps, alpha, by_target, **filters)

    if perf is not None:
        warnings.warn("main_results_table: `perf` ignored with several adaptation methods (W&B runs carry no "
                      "adaptation method); rows without bootstrap IBS keep dIBS = NaN.")
    t = tab[(tab.level == level) & tab.adaptation_method.isin(methods) & tab.rep.isin(reps) & tab.cohort.isin(TG)]
    for col, val in filters.items():
        t = t[t[col] == val]
    if common_targets:
        n_methods = t.groupby("rep").adaptation_method.nunique()            # methods run for each rep
        have = t.groupby(["rep", "cohort"]).adaptation_method.nunique()     # methods run for each (rep, target)
        keep = {rc for rc, n in have.items() if n == n_methods[rc[0]]}
        dropped = sorted(set(have.index) - keep)
        if dropped:
            warnings.warn(f"common_targets: {len(dropped)} (rep, target) left out (not run with every method of "
                          f"the rep): {dropped}")
        t = t[[rc in keep for rc in zip(t.rep, t.cohort)]]

    parts = []
    for m in methods:
        reps_m = [r for r in reps if ((t.adaptation_method == m) & (t.rep == r)).any()]   # e.g. meta: MeL reps only
        if reps_m:
            with warnings.catch_warnings():
                if common_targets:       # pairs dropped above were already reported once
                    warnings.filterwarnings("ignore", message="no run for")
                parts.append(_main_results_one_method(t, None, level, m, reps_m, alpha, by_target, **filters))
    if not parts:
        raise ValueError(f"no run left for methods {methods} at level={level!r} (filters={filters})")
    out = pd.concat(parts, ignore_index=True)
    rep_pos = {r: i for i, r in enumerate(reps)}
    m_pos = {m: i for i, m in enumerate(methods)}
    t_pos = {**{short(c): i for i, c in enumerate(TG)}, "pooled": len(TG)}           # targets first, pooled last
    out = (out.assign(_r=out.rep.map(rep_pos), _m=out.adaptation_method.map(m_pos), _t=out.target.map(t_pos))
              .sort_values(["_r", "_m", "_t"]).drop(columns=["_r", "_m", "_t"]).reset_index(drop=True))
    if common_targets:
        spread = out.groupby(["rep", "target"]).zs_C.agg(lambda x: x.max() - x.min())
        if (spread > 1e-9).any():
            warnings.warn("zero-shot C differs across the methods of a rep (different checkpoint or split between "
                          f"experiment folders; see adapt_strategies.check_zero_shot): {spread[spread > 1e-9].round(4).to_dict()}")
    out.attrs.update(level=level, alpha=alpha, methods=methods, common_targets=common_targets, by_target=by_target)
    return out


def _row_finish(row, strat, dcols, perf, mod, variants, cohorts):
    """ibs_source, W&B IBS fallback (mean of test_ibs_delta over `cohorts`) and the DL rule, for one output row."""
    row["ibs_source"] = "bootstrap" if pd.notna(row["dIBS"]) else None
    if row["ibs_source"] is None and perf is not None:
        _perf_one_per_key(perf, "main_results_table (W&B IBS fallback)")
        w = perf[(perf.modality == WANDB_MODALITY[mod]) & perf.variant.isin(variants) & perf.target.isin(cohorts)]
        if len(w):
            row.update(dict.fromkeys([c for c in dcols if c.startswith("dIBS")], np.nan),
                       dIBS=w.ibs_delta.mean(), ibs_source="wandb point")
    row["zero_shot_random"] = strat == "DL"
    if strat == "DL":
        row.update(dict.fromkeys(dcols, np.nan), ibs_source=None)
    return row


def _main_results_one_method(tab, perf=None, level="patient", adaptation_method=None, reps=REPS, alpha=0.05,
                             by_target=False, **filters):
    """
    Main results table (manuscript Table 2) for ONE adaptation method: per representation, pooled over the target
    cohorts, zero-shot C, adapted C, ΔC = adapted − zero-shot and ΔIBS, each with a 95 % CI; with by_target=True
    also one row per target (see main_results_table).

    Reuses fig1_table (run selection; raises on duplicate runs), _pool_rows (equal-weight mean over targets,
    SE = sqrt(sum SE_t^2) / n_targets, normal CI) and delta_table(kind='adaptation') for the Δ columns, so ΔC / ΔIBS
    are the rows of delta_table (both intervals: episodes fixed *_lo/_hi, episodes resampled *_pe_lo/_pe_hi).

    DL rows: the zero-shot model is the random initialisation, so ΔC / ΔIBS are set to NaN (not an adaptation gain)
    and zero_shot_random=True.
    IBS: bootstrap ΔIBS when the runs have calibration rows (ibs_source='bootstrap'); otherwise, if `perf`
    (D['perf'], load_wandb_perf) is given, the mean over the same targets of the W&B test_ibs_delta (per-target rows:
    that target's value), without CI (ibs_source='wandb point'; W&B values are slide level).

    Args:
        tab               : output of adaptation_delta_ci (needs rep column).
        perf              : W&B table (D['perf']) for the IBS fallback, or None.
        level             : 'patient' or 'slide'.
        by_target         : also emit one row per target (target = short cohort name) before the pooled row.
        adaptation_method, reps, **filters : run selection, see fig1_table (e.g. adaptation_method='head',
                            contrastive=False).
    Returns:
        DataFrame, one row per rep (x target if by_target): rep, modality, strategy, adaptation_method, target,
        n_targets, targets, zs_C/zs_lo/zs_hi, ad_C/ad_lo/ad_hi, ad_pe_lo/ad_pe_hi (adapted C, episodes resampled;
        pooled from c_adapted_se_pe, NaN when the runs' table predates it), dC/dC_lo/dC_hi/dC_pe_lo/dC_pe_hi/dC_p,
        dIBS/dIBS_lo/dIBS_hi/dIBS_pe_lo/dIBS_pe_hi/dIBS_p, ibs_source, zero_shot_random.
        Format with format_main_results, plot with plot_main_results_by_target.
    """
    g = fig1_table(tab, level=level, adaptation_method=adaptation_method, reps=reps, **filters).reset_index()
    found = sorted(set(g.adaptation_method.dropna())) if "adaptation_method" in g else []
    method = adaptation_method or (found[0] if len(found) == 1 else None)
    # per-target AND pooled rows of delta_table, indexed by (comparison, target) -> one Series per lookup
    dt = delta_table(tab, kind="adaptation", level=level, adaptation_method=adaptation_method, reps=reps,
                     alpha=alpha, pooled_only=not by_target, **filters).set_index(["comparison", "target"])
    if dt.index.duplicated().any():
        raise ValueError("delta_table returned several rows per (comparison, target):\n"
                         + dt[dt.index.duplicated(keep=False)].to_string())
    dcols = [c for c in DELTA_COLS if c.startswith(("dC", "dIBS"))]
    t_pos = {c: i for i, c in enumerate(TG)}
    rows = []
    for k in reps:
        d = g[g.rep == k]
        if d.empty:
            continue
        mod, strat = k.split("_")
        name = f"{k.replace('_', ' ')}: adapted − zero-shot"
        variants = d.variant.unique() if "variant" in d else []
        base = dict(rep=k, modality=mod, strategy=strat, adaptation_method=method)
        if by_target:
            for _, r in d.sort_values("cohort", key=lambda s: s.map(t_pos)).iterrows():
                tg = short(r.cohort)
                row = dict(base, target=tg, n_targets=1, targets=tg,
                           zs_C=r.c_base, zs_lo=r.c_base_ci_lo, zs_hi=r.c_base_ci_hi,
                           ad_C=r.c_adapted, ad_lo=r.c_adapted_ci_lo, ad_hi=r.c_adapted_ci_hi,
                           ad_pe_lo=r.get("c_adapted_ci_pe_lo", np.nan), ad_pe_hi=r.get("c_adapted_ci_pe_hi", np.nan),
                           **dt.loc[(name, tg), dcols].to_dict())
                rows.append(_row_finish(row, strat, dcols, perf, mod, variants, [r.cohort]))
        zs, ad = _pool_rows(d, "c_base", "c_base_se", alpha), _pool_rows(d, "c_adapted", "c_adapted_se", alpha)
        ad_pe = _pool_rows(d, "c_adapted", "c_adapted_se_pe", alpha) if _has_se(d, "c_adapted_se_pe") else (np.nan,) * 4
        row = dict(base, target="pooled", n_targets=len(d), targets=",".join(short(c) for c in sorted(d.cohort)),
                   zs_C=zs[0], zs_lo=zs[1], zs_hi=zs[2], ad_C=ad[0], ad_lo=ad[1], ad_hi=ad[2],
                   ad_pe_lo=ad_pe[1], ad_pe_hi=ad_pe[2],
                   **dt.loc[(name, "pooled"), dcols].to_dict())
        rows.append(_row_finish(row, strat, dcols, perf, mod, variants, list(d.cohort)))
    out = pd.DataFrame(rows)
    out.attrs.update(level=level, alpha=alpha, methods=[method], common_targets=False, by_target=by_target)
    return out


def _ad_ci(r, sfx):
    """(lo, hi) of the adapted C of one main_results_table row: episodes-resampled when sfx='_pe' and available,
    else episodes fixed."""
    lo, hi = getattr(r, f"ad{sfx}_lo", np.nan), getattr(r, f"ad{sfx}_hi", np.nan)
    return (lo, hi) if pd.notna(lo) else (r.ad_lo, r.ad_hi)


def format_main_results(mt, digits=3, episodes="fixed"):
    """
    Display version of main_results_table: one string column per metric, 'estimate [lo, hi]'.
    episodes : CI of the adapted C and Δ columns, 'fixed' (test patients resampled) or 'resampled' (episodes
               resampled too; adapted C falls back to 'fixed' for tables built before c_adapted_se_pe existed).
    Adds an Adaptation column when mt holds several methods and a Target column when it holds per-target rows
    (main_results_table(by_target=True)).
    Marks: † zero-shot of a random initialisation (DL); ‡ ΔIBS is a W&B point estimate (no CI).
    """
    sfx = {"fixed": "", "resampled": "_pe"}[episodes]
    f = lambda v, s=False: "–" if pd.isna(v) else (f"{v + 0.0:+.{digits}f}" if s else f"{v:.{digits}f}").replace(
        f"-{0:.{digits}f}", f"{0:.{digits}f}").replace(f"+{0:.{digits}f}", f"{0:.{digits}f}")     # no signed zero
    ci = lambda m, lo, hi, s=False: f(m, s) + ("" if pd.isna(lo) else f" [{f(lo, s)}, {f(hi, s)}]")
    cols = {"Modality": mt.modality.map(MAIN_MODALITY), "Strategy": mt.strategy.map(MAIN_STRATEGY)}
    if "adaptation_method" in mt and mt.adaptation_method.nunique() > 1:
        cols["Adaptation"] = mt.adaptation_method
    by_target = "target" in mt and (mt.target != "pooled").any()
    if by_target:
        cols["Target"] = mt.target
    out = pd.DataFrame({
        **cols,
        "Zero-shot C": [ci(r.zs_C, r.zs_lo, r.zs_hi) + (" †" if r.zero_shot_random else "") for r in mt.itertuples()],
        "Adapted C": [ci(r.ad_C, *_ad_ci(r, sfx)) + (" ◊" if sfx and pd.isna(getattr(r, "ad_pe_lo", np.nan)) else "")
                      for r in mt.itertuples()],
        "ΔC": [ci(r.dC, getattr(r, f"dC{sfx}_lo"), getattr(r, f"dC{sfx}_hi"), True) for r in mt.itertuples()],
        "ΔIBS": [ci(r.dIBS, getattr(r, f"dIBS{sfx}_lo"), getattr(r, f"dIBS{sfx}_hi"), True)
                 + (" ‡" if r.ibs_source == "wandb point" else "") for r in mt.itertuples()],
    })
    scope = ("Per target (bootstrap percentile CI) and pooled over targets (normal CI)" if by_target
             else "Pooled over targets")
    out.attrs["note"] = (f"{scope}, {mt.attrs.get('level', '')} level, 95% CI (adapted C and Δ: episodes {episodes}; "
                         "zero-shot C does not depend on the episodes). "
                         + ("◊ adapted-C interval with episodes FIXED: the table was built before the episodes-resampled "
                            "SE existed (rebuild tab with the updated paired_bootstrap). "
                            if episodes == "resampled" and ("ad_pe_lo" not in mt or mt.ad_pe_lo.isna().any()) else "")
                         + "† random initialisation (no source training): no adaptation gain reported. "
                         "‡ W&B point estimate, no CI.")
    return out


def plot_main_results_by_target(mt, metric="C", episodes="resampled", reps=None, methods=None, show_pooled=True,
                                ylim=None, title=None, sig="resampled"):
    """
    Per-target view of main_results_table(by_target=True): one panel per representation (rows = modality,
    columns = strategy), x = target cohorts (+ 'pooled', shaded, if show_pooled).

        metric='C'    : zero-shot C (open grey) and adapted C of each adaptation method (filled, method colour /
                        marker, dodged), 95 % CI; dotted line at C = 0.5.
        metric='dC'   : ΔC = adapted − zero-shot per method (> 0 = adaptation helps);
        metric='dIBS' : ΔIBS = adapted − zero-shot per method (< 0 = adaptation helps).
                        For Δ: thick bar = CI episodes fixed, thin bar = episodes resampled (episodes='both');
                        filled marker = the CI chosen by `sig` excludes 0 ('resampled' by default, the interval of
                        the tables; with episodes='fixed' / 'resampled' the fill follows the bar drawn). DL panels are left
                        empty (zero-shot = random init, no adaptation gain).
    Per-target CIs are bootstrap percentile intervals; pooled CIs are the normal intervals of _pool_rows.

    Args:
        mt          : output of main_results_table(..., by_target=True) (one or several adaptation methods).
        metric      : 'C' | 'dC' | 'dIBS'.
        episodes    : 'fixed' | 'resampled' | 'both' — Δ interval(s) drawn. metric='C': the adapted C gets the
                      episodes-resampled interval unless episodes='fixed' (zero-shot C has a single interval).
        sig         : 'resampled' | 'fixed' — interval that decides the filled Δ marker when episodes='both'.
        reps        : representations to draw (default: all in mt, REPS order).
        methods     : adaptation methods to draw (default: all in mt).
        show_pooled : add the pooled column.
        ylim        : shared y limits.
    Returns the matplotlib Figure.
    """
    if metric not in ("C", "dC", "dIBS"):
        raise ValueError("metric must be 'C', 'dC' or 'dIBS'")
    if episodes not in ("fixed", "resampled", "both"):
        raise ValueError("episodes must be 'fixed', 'resampled' or 'both'")
    if "target" not in mt or not (mt.target != "pooled").any():
        raise ValueError("mt has no per-target rows: build it with main_results_table(..., by_target=True)")
    mt = mt.assign(adaptation_method=mt.adaptation_method.fillna("adapted"))
    reps = [r for r in (reps or REPS) if r in set(mt.rep)]
    methods = [m for m in (methods or list(dict.fromkeys(mt.adaptation_method))) if m in set(mt.adaptation_method)]
    mt = mt[mt.rep.isin(reps) & mt.adaptation_method.isin(methods)]
    mods = list(dict.fromkeys(r.split("_", 1)[0] for r in reps))
    strats = [s for s in ("DL", "PFL", "MeL", "PFL+MeL") if any(r.split("_", 1)[1] == s for r in reps)]
    strats += sorted({r.split("_", 1)[1] for r in reps} - set(strats))
    cols = [short(c) for c in TG if short(c) in set(mt.target)] + (["pooled"] if show_pooled else [])
    mcol = {m: MAIN_MCOL.get(m, SC.get(m, f"C{i}")) for i, m in enumerate(methods)}
    mmk = {m: MAIN_MMK.get(m, "D") for m in methods}
    slots = (["zero-shot"] if metric == "C" else []) + methods
    w = 0.8 / len(slots)
    if sig not in ("fixed", "resampled"):
        raise ValueError("sig must be 'fixed' or 'resampled'")
    if episodes != "both":
        sig = episodes
    sig_sfx = "_pe" if sig == "resampled" else ""
    ad_sfx = "" if episodes == "fixed" else "_pe"          # adapted C interval (falls back to fixed if missing)

    fig, axes = plt.subplots(len(mods), len(strats), figsize=(0.62 * len(cols) * len(strats) + 1.6, 2.3 * len(mods) + 1.0),
                             sharey=True, squeeze=False)
    for ax in axes.ravel():
        ax.set_visible(False)
    for r in reps:
        mod, st = r.split("_", 1)
        ax = axes[mods.index(mod), strats.index(st)]
        ax.set_visible(True)
        d = mt[mt.rep == r]
        for i, c in enumerate(cols):
            dc = d[d.target == c].drop_duplicates("adaptation_method").set_index("adaptation_method")
            if dc.empty:
                continue
            for j, k in enumerate(slots):
                xx = i - 0.4 + (j + 0.5) * w
                if k == "zero-shot":
                    q = dc.iloc[0]          # zero-shot is shared by the methods of a rep (common_targets)
                    ax.errorbar(xx, q.zs_C, yerr=[[q.zs_C - q.zs_lo], [q.zs_hi - q.zs_C]], fmt="o", mfc="white",
                                mec="0.35", ecolor="0.6", ms=4, lw=0.9, zorder=3)
                    continue
                if k not in dc.index:
                    continue
                q = dc.loc[k]
                if metric == "C":
                    a_lo, a_hi = _ad_ci(q, ad_sfx)
                    ax.errorbar(xx, q.ad_C, yerr=[[q.ad_C - a_lo], [a_hi - q.ad_C]], fmt=mmk[k], color=mcol[k],
                                mec="k", mew=0.3, ms=4.5, lw=0.9, zorder=3)
                    continue
                if pd.isna(q[metric]):
                    continue
                if episodes in ("both", "resampled") and pd.notna(q[f"{metric}_pe_lo"]):
                    ax.plot([xx, xx], [q[f"{metric}_pe_lo"], q[f"{metric}_pe_hi"]], color=mcol[k],
                            lw=1.0 if episodes == "both" else 2.4, zorder=2, solid_capstyle="butt")
                if episodes in ("both", "fixed") and pd.notna(q[f"{metric}_lo"]):
                    ax.plot([xx, xx], [q[f"{metric}_lo"], q[f"{metric}_hi"]], color=mcol[k], lw=2.4, zorder=2,
                            solid_capstyle="butt")
                lo, hi = q[f"{metric}{sig_sfx}_lo"], q[f"{metric}{sig_sfx}_hi"]
                sig = pd.notna(lo) and (lo > 0 or hi < 0)
                ax.plot(xx, q[metric], mmk[k], ms=5, mfc=mcol[k] if sig else "white", mec="k" if sig else mcol[k],
                        mew=0.5 if sig else 1.0, zorder=4)
        if show_pooled:
            ax.axvspan(len(cols) - 1.5, len(cols) - 0.5, color="0.95", zorder=0)
        ax.axhline(0.5 if metric == "C" else 0.0, color="0.5" if metric == "C" else "0.35",
                   lw=0.7 if metric == "C" else 0.8, ls=":" if metric == "C" else "-", zorder=0)
        if metric != "C" and st == "DL":
            ax.text(0.5, 0.5, "no adaptation gain\n(zero-shot = random init)", transform=ax.transAxes, ha="center",
                    va="center", fontsize=7.5, color="0.45")
        ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, fontsize=7.5)
        ax.set_xlim(-0.5, len(cols) - 0.5)
        ax.set_title(f"{MAIN_MODALITY.get(mod, mod)} · {st}" + (" †" if st == "DL" and metric == "C" else ""),
                     fontsize=9, loc="left")
        ax.grid(axis="y", color="0.93", lw=0.6, zorder=0)
    ylab = {"C": "C-index", "dC": "ΔC (adapted − zero-shot)", "dIBS": "ΔIBS (adapted − zero-shot)"}[metric]
    for row in axes:                         # y label + ticks on the first visible panel of every row
        vis = [a for a in row if a.get_visible()]
        if vis:
            vis[0].set_ylabel(ylab, fontsize=9)
            vis[0].yaxis.set_tick_params(labelleft=True)
    if ylim:
        axes[0, 0].set_ylim(*ylim)
    hs = ([mpl.lines.Line2D([], [], marker="o", ls="", mfc="white", mec="0.35", ms=5, label="zero-shot")]
          if metric == "C" else [])
    hs += [mpl.lines.Line2D([], [], marker=mmk[m], ls="", color=mcol[m], mec="k", mew=0.4, ms=5.5,
                            label=ADAPT_METHOD_NAME.get(m, m)) for m in methods]
    if metric != "C":
        if episodes == "both":
            hs += [mpl.lines.Line2D([], [], color="0.4", lw=2.4, label="95% CI, episodes fixed"),
                   mpl.lines.Line2D([], [], color="0.4", lw=1.0, label="95% CI, episodes resampled")]
        hs += [mpl.lines.Line2D([], [], marker="o", ls="", mfc="white", mec="0.3", label="open: CI includes 0")]
    fig.legend(handles=hs, loc="lower center", ncol=len(hs), frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.01))
    what = {"C": "Zero-shot and adapted C", "dC": "Adaptation gain ΔC (> 0 better)",
            "dIBS": "Adaptation ΔIBS (< 0 better)"}[metric]
    ci_txt = "" if metric == "C" else f", Δ CI episodes {episodes}"
    fig.suptitle(title or f"{what} per target, {mt.attrs.get('level', '')} level, 95% CI{ci_txt}"
                          + (" († zero-shot = random init)" if metric == "C" and "DL" in strats else ""),
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    return fig


    