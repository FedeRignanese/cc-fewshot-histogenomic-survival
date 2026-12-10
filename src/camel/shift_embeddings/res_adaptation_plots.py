"""
Adaptation results explorer (companion to res_explorer_2.ipynb).

    from res_adaptation_plots import collect_adapt_res, plot_adaptation_grid, plot_adaptation_all

collect_adapt_res(roots)      -> one row per (cohort, model, strategy, adaptation method) run
plot_adaptation_grid(df, ...) -> plot_metric_grid-style figure(s): one panel per cohort,
                                 x groups / colours / separate figures chosen among
                                 modality (model), learning strategy, adaptation method
plot_adaptation_all(df, ...)  -> the three standard views (by modality, by strategy, by adaptation method)

Result layout written by main_wandb(_ADAPT).py:
    <output_dir>/<strategy>/<basename>/<method>/<run_mode>/<model>_target_<cohort>/<run>/
        results/test_results.pkl   configs/*_config.yaml   metadata.json
"""
import json
import warnings
from pathlib import Path

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

TRAIN_LABELS = {"direct": "DL", "pretrain": "PFL", "meta": "MeL", "pretrain_meta": "MePFL"}
ADAPT_LABELS = {"full": "Full FT", "head": "Head-only", "lp_ft": "LP-FT", "llrd": "LLRD",
                "lora": "LoRA", "meta": "K-step SGD", "finetune": "Fine-tune (legacy)"}
MODEL_LABELS = {"RNA_only": "RNA", "WSI_only": "WSI", "MM": "WSI+RNA", "MM_Cox": "WSI+RNA",
                "MM_Contrastive": "WSI+RNA contr.", "MM_SurvCon": "WSI+RNA contr."}

COHORT_ORDER = ["TCGA-BRCA", "TCGA-KIRC", "TCGA-LUAD", "TCGA-HNSC", "TCGA-BLCA"]
MODEL_ORDER = ["WSI_only", "RNA_only", "MM", "MM_Contrastive"]
TRAINING_ORDER = ["direct", "pretrain", "meta", "pretrain_meta"]
ADAPT_ORDER = ["full", "head", "lp_ft", "llrd", "lora", "meta", "finetune"]

COLORS = {
    "training":   {"direct": "tab:blue", "pretrain": "tab:orange", "meta": "yellowgreen",
                   "pretrain_meta": "tab:red"},
    "adaptation": {"full": "tab:blue", "head": "tab:orange", "lp_ft": "tab:green", "llrd": "tab:red",
                   "lora": "tab:purple", "meta": "tab:brown", "finetune": "tab:gray"},
    "model":      {"WSI_only": "#c51b7d", "RNA_only": "#4d9221", "MM": "#2166ac", "MM_Contrastive": "#67a9cf"},
}
LABELS = {"training": TRAIN_LABELS, "adaptation": ADAPT_LABELS, "model": MODEL_LABELS}
ORDERS = {"training": TRAINING_ORDER, "adaptation": ADAPT_ORDER, "model": MODEL_ORDER,
          "cohort_test": COHORT_ORDER}
NAMES = {"training": "learning strategy", "adaptation": "adaptation", "model": "modality",
         "cohort_test": "cohort"}


# ----------------------------------------------------------------------------- collection
def collect_adapt_res(roots, contains=(), pattern="results/test_results.pkl", keep="latest"):
    """
    Collect adaptation results below one or more roots (searched recursively).

    roots    : path or list of paths, e.g. RES_MM = ".../FixedCohorts/MM/survival"
               (or narrower: ".../MM/survival/pretrain/Exp03_adapt").
    contains : path substrings that must ALL be present (e.g. "Exp03_adapt").
    keep     : "latest" keeps the most recent run when the same (cohort, model, strategy, adaptation)
               was run more than once; "all" keeps every run (column `run`).

    Columns used by the plots: cohort_test, model, modality, training, adaptation, n_test_patients,
    n_reps, n_episodes, cindex_base / cindex_mean / cindex_std (grand means, as before),
    base_per_rep, raw (n_reps x n_episodes), delta_per_rep, frac_splits_improved.
    """
    roots = [roots] if isinstance(roots, (str, Path)) else list(roots)
    contains = [contains] if isinstance(contains, str) else list(contains)
    rows = []
    for root in map(Path, roots):
        for pkl in sorted(root.rglob(pattern)):
            if not all(c in str(pkl) for c in contains):
                continue
            run_dir = pkl.parents[1]
            try:
                res = pd.read_pickle(pkl)
            except Exception as e:                                     # partially written / corrupt
                print(f"[WARN] {pkl}: {e}")
                continue
            if "_target_" not in run_dir.parent.name:
                print(f"[SKIP] unexpected layout: {run_dir}")
                continue
            model, cohort = run_dir.parent.name.split("_target_", 1)
            meta_path = run_dir / "metadata.json"
            meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
            cfg_paths = list((run_dir / "configs").glob("*_config.yaml"))
            cfg = yaml.safe_load(cfg_paths[0].read_text()) if cfg_paths else {}

            training = meta.get("learning_method") or next(
                (p for p in reversed(run_dir.parts) if p in TRAIN_LABELS), None)
            raw = np.atleast_2d(np.asarray(res["raw_test_metrics"], dtype=float))   # (n_reps, n_episodes)
            base = np.asarray(res.get("test_metric_base_per_rep", [res["test_metric_base"]] * raw.shape[0]),
                              dtype=float)
            delta = raw.mean(axis=1) - base
            lam = float(((cfg.get("train") or {}).get("loss") or {}).get("lambda_cos", 0.0) or 0.0)
            metric = "cindex" if cfg.get("task", "survival") == "survival" else "roc_auc"
            rows.append({
                "cohort_test": res.get("cohort_test", cohort),
                "model": model,
                "modality": MODEL_LABELS.get(model, model),
                "contrastive": lam > 0,
                "training": training,
                "adaptation": res.get("adaptation_method"),
                "early_stopping": res.get("early_stopping"),
                "metric": metric,
                "n_test_patients": res.get("n_test_patients"),
                "n_train_patients": res.get("n_train_patients"),
                "n_reps": raw.shape[0],
                "n_episodes": raw.shape[1],
                "cindex_base": float(base.mean()),
                "cindex_mean": float(raw.mean()),
                "cindex_std": float(raw.std()),
                "cindex_delta": float(delta.mean()),
                "delta_sd_splits": float(delta.std(ddof=1)) if delta.size > 1 else np.nan,
                "frac_splits_improved": float((delta > 0).mean()),
                "frac_episodes_improved": float((raw > base[:, None]).mean()),
                "base_per_rep": base,
                "raw": raw,
                "delta_per_rep": delta,
                "rep_seeds": res.get("rep_seeds"),
                "timestamp": meta.get("timestamp", ""),
                "run": run_dir.name,
                "run_dir": str(run_dir),
            })
    df = pd.DataFrame(rows)
    if df.empty:
        print("No results found.")
        return df
    key = ["cohort_test", "model", "training", "adaptation"]
    dup = df.duplicated(key, keep=False)
    if dup.any():
        print(f"[INFO] {dup.sum()} rows share (cohort, model, strategy, adaptation) with another run"
              + ("; keeping the latest of each." if keep == "latest" else "."))
        if keep == "latest":
            df = df.sort_values("timestamp").drop_duplicates(key, keep="last")
    # fill n_test_patients per cohort (as in res_explorer_2)
    df["n_test_patients"] = df.groupby("cohort_test")["n_test_patients"].transform(
        lambda x: x.fillna(x.dropna().iloc[0]) if x.notna().any() else x)
    print(f"Collected {len(df)} runs | models {sorted(df.model.unique())} | strategies "
          f"{sorted(df.training.dropna().unique())} | adaptation {sorted(df.adaptation.dropna().unique())}")
    return df.sort_values(key).reset_index(drop=True)


# ----------------------------------------------------------------------------- statistics
ERR_LABEL = {"split_sd": "mean ± SD across splits", "mean_std": "mean ± SD (all episodes)",
             "median_iqr": "median, IQR (all episodes)", "mean_ci": "mean ± 95% CI across splits"}


def _stats(row, value, error_type):
    """(centre, lower_err, upper_err, zero_shot) for one run."""
    raw, base = row["raw"], row["base_per_rep"]
    if value == "delta":
        per_split = raw.mean(axis=1) - base
        episodes = (raw - base[:, None]).ravel()
        ref = 0.0
    else:
        per_split = raw.mean(axis=1)
        episodes = raw.ravel()
        ref = float(base.mean())
    if error_type == "split_sd":
        if per_split.size == 1:                                  # one split only: SD across its episodes
            warnings.warn("run with a single target split: error bar = SD across episodes "
                          "(re-run with adaptation.reps > 1 for split-level variability)", stacklevel=3)
            return per_split.mean(), episodes.std(), episodes.std(), ref
        e = per_split.std(ddof=1)
        return per_split.mean(), e, e, ref
    if error_type == "mean_ci":
        x = per_split if per_split.size > 1 else episodes        # single split -> over episodes
        e = 1.96 * x.std(ddof=1) / np.sqrt(x.size) if x.size > 1 else 0.0
        return x.mean(), e, e, ref
    if error_type == "mean_std":
        return episodes.mean(), episodes.std(), episodes.std(), ref
    if error_type == "median_iqr":
        m, q1, q3 = np.median(episodes), *np.percentile(episodes, [25, 75])
        return m, m - q1, q3 - m, ref
    raise ValueError(f"error_type must be one of {list(ERR_LABEL)}")


def _levels(df, col, order):
    present = list(df[col].dropna().unique())
    order = order if order is not None else ORDERS.get(col)
    if order is None:
        return sorted(present)
    return [v for v in order if v in present] + sorted(v for v in present if v not in order)


# ----------------------------------------------------------------------------- plotting
def plot_adaptation_grid(
    df,
    x_col="training",           # x-axis groups
    hue_col="adaptation",       # colour / offset within a group
    figure_col="model",         # one figure per value (None -> single figure)
    panel_col="cohort_test",    # one panel per value
    value="cindex",             # "cindex" (absolute, zero-shot shown in black) | "delta" (adapted - zero-shot)
    error_type="split_sd",      # "split_sd" | "mean_ci" | "mean_std" | "median_iqr"
    x_order=None, hue_order=None, figure_order=None, panel_order=None,
    hue_colors=None,
    annotate_improved=False,    # write k/R = splits in which adaptation beat zero-shot under each point
    ncols=3,
    ylim=None,
    figsize_per_panel=(6, 5),
    offset_step=None,
    capsize=4, markersize=6, base_marker_size=50,
    ylabel=None,
    suptitle="",
    show=True,
    save_dir=None, save_fmt=("png", "pdf"),
):
    """
    plot_metric_grid-style grid for the adaptation experiments.

    Each panel is a cohort. Within it, points are grouped on the x-axis by `x_col` and offset/coloured
    by `hue_col`; one figure is drawn per value of `figure_col`. Any of 'model' (modality),
    'training' (learning strategy), 'adaptation' can be used for x / hue / figure, e.g.
        x='training',   hue='adaptation', figure='model'        (one figure per modality)
        x='model',      hue='adaptation', figure='training'     (one figure per strategy)
        x='model',      hue='training',   figure='adaptation'   (one figure per adaptation method;
                                                                  the layout of plot_metric_grid)
    Zero-shot (value='cindex'): black marker = zero-shot C-index of the same model/strategy on the same
    splits. It does not depend on the adaptation method, so when hue='adaptation' it is drawn once per
    x group as a black bar spanning the group; otherwise as a diamond at each point (as before).
    value='delta' plots adapted - zero-shot per split, with a dashed line at 0.

    Returns {figure value: matplotlib Figure}.
    """
    if df.empty:
        raise ValueError("empty dataframe")
    if value not in ("cindex", "delta"):
        raise ValueError("value must be 'cindex' or 'delta'")
    for c in (x_col, hue_col, panel_col) + ((figure_col,) if figure_col else ()):
        if c not in df.columns:
            raise KeyError(f"column {c!r} not in df")

    panels = _levels(df, panel_col, panel_order)
    xs = _levels(df, x_col, x_order)
    hues = _levels(df, hue_col, hue_order)
    figs_vals = _levels(df, figure_col, figure_order) if figure_col else [None]
    lab = lambda col, v: LABELS.get(col, {}).get(v, str(v))
    palette = dict(COLORS.get(hue_col, {}))
    if hue_colors:
        palette.update(hue_colors)
    cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for i, h in enumerate(hues):
        palette.setdefault(h, cycle[i % len(cycle)])
    step = offset_step or min(0.8 / max(len(hues), 1), 0.18)
    offsets = {h: (j - (len(hues) - 1) / 2) * step for j, h in enumerate(hues)}
    metric = df["metric"].iloc[0] if "metric" in df else "cindex"
    mname = "C-index" if metric == "cindex" else "AUROC"
    ylabel = ylabel or (mname if value == "cindex" else f"Δ {mname} (adapted − zero-shot)")
    base_varies_with_hue = hue_col != "adaptation"

    out = {}
    for fv in figs_vals:
        dff = df if fv is None else df[df[figure_col] == fv]
        if dff.empty:
            continue
        nrows = int(np.ceil(len(panels) / ncols))
        fig, axes = plt.subplots(nrows, ncols, sharey=True, squeeze=False,
                                 figsize=(figsize_per_panel[0] * ncols, figsize_per_panel[1] * nrows))
        axes_flat = list(axes.flat)
        shown_base = False
        for ax, pv in zip(axes_flat, panels):
            sub = dff[dff[panel_col] == pv]
            if sub.empty:
                ax.set_visible(False)
                continue
            if panel_col == "cohort_test" and sub["n_test_patients"].notna().any():
                ax.set_title(f"{pv} (n={int(sub['n_test_patients'].dropna().iloc[0])})")
            else:
                ax.set_title(lab(panel_col, pv))
            for xi, xv in enumerate(xs):
                grp = sub[sub[x_col] == xv]
                bases = []
                for hv in hues:
                    r = grp[grp[hue_col] == hv]
                    if r.empty:
                        continue
                    if len(r) > 1:
                        warnings.warn(f"{len(r)} runs for {fv}/{pv}/{xv}/{hv}; using the first "
                                      "(collect with keep='latest' or filter the dataframe)")
                    row = r.iloc[0]
                    c, lo, hi, ref = _stats(row, value, error_type)
                    x = xi + offsets[hv]
                    ax.errorbar(x, c, yerr=[[lo], [hi]], fmt="o", color=palette[hv], capsize=capsize,
                                capthick=1.2, elinewidth=1.2, markersize=markersize, zorder=3)
                    bases.append((x, ref))
                    if annotate_improved and row["n_reps"] > 1:
                        k = int(round(row["frac_splits_improved"] * row["n_reps"]))
                        ax.annotate(f"{k}/{row['n_reps']}", (x, c - lo), xytext=(0, -9),
                                    textcoords="offset points", ha="center", va="top", fontsize=8,
                                    color=palette[hv])
                if value == "cindex" and bases:
                    shown_base = True
                    if base_varies_with_hue:
                        ax.scatter([b[0] for b in bases], [b[1] for b in bases], marker="D", facecolors="none",
                                   edgecolors="black", linewidths=1.5, s=base_marker_size, zorder=4)
                    else:
                        ref = np.mean([b[1] for b in bases])
                        half = max(step * (len(hues) - 1) / 2, step) + step / 2
                        ax.hlines(ref, xi - half, xi + half, colors="black", linewidth=2.2, zorder=4)
            if value == "delta":
                ax.axhline(0, color="black", linestyle="--", linewidth=1, zorder=1)
            ax.set_xticks(range(len(xs)))
            ax.set_xticklabels([lab(x_col, v) for v in xs], rotation=25 if len(xs) > 3 else 0,
                               ha="right" if len(xs) > 3 else "center")
            ax.set_xlim(-0.5, len(xs) - 0.5)
            if ylim:
                ax.set_ylim(ylim)
            ax.set_ylabel(ylabel)
            ax.yaxis.grid(True, linewidth=0.5, alpha=0.7)
            ax.set_axisbelow(True)
        for ax in axes_flat[len(panels):]:
            ax.set_visible(False)

        handles = [mlines.Line2D([], [], color=palette[h], marker="o", linestyle="-", markersize=6,
                                 label=lab(hue_col, h)) for h in hues]
        if shown_base:
            handles.append(mlines.Line2D([], [], color="black", markerfacecolor="none",
                                         marker="D" if base_varies_with_hue else None,
                                         linestyle="None" if base_varies_with_hue else "-",
                                         linewidth=2.2, markersize=6, label="zero-shot"))
        title = f"{NAMES.get(hue_col, hue_col)}\n({ERR_LABEL[error_type]})"
        leg_ax = axes_flat[len(panels)] if len(axes_flat) > len(panels) else None
        if leg_ax is not None:
            leg_ax.set_visible(True)
            leg_ax.axis("off")
            leg_ax.legend(handles=handles, title=title, loc="center left", frameon=False)
        else:
            fig.legend(handles=handles, title=title, loc="center left", bbox_to_anchor=(1.0, 0.5))
        head = suptitle or (f"{NAMES.get(figure_col, figure_col).capitalize()}: {lab(figure_col, fv)}"
                            if fv is not None else "")
        if head:
            fig.suptitle(head, fontweight="bold")
        fig.tight_layout()
        if save_dir:
            Path(save_dir).mkdir(parents=True, exist_ok=True)
            stem = f"adapt_{value}_x-{x_col}_hue-{hue_col}" + (f"_{figure_col}-{fv}" if fv is not None else "")
            for fmt in ([save_fmt] if isinstance(save_fmt, str) else save_fmt):
                fig.savefig(Path(save_dir) / f"{stem}.{fmt}", dpi=300, bbox_inches="tight")
        if show:
            plt.show()
        out[fv] = fig
    return out


def plot_adaptation_all(df, value="cindex", **kw):
    """
    The three standard views, each with one panel per cohort:
      1. by modality          : one figure per model,      x = strategy, colour = adaptation method
      2. by strategy          : one figure per strategy,   x = modality, colour = adaptation method
      3. by adaptation method : one figure per method,     x = modality, colour = strategy
    Returns {"by_modality": {...}, "by_strategy": {...}, "by_adaptation": {...}}.
    """
    return {
        "by_modality":   plot_adaptation_grid(df, x_col="training", hue_col="adaptation",
                                              figure_col="model", value=value, **kw),
        "by_strategy":   plot_adaptation_grid(df, x_col="model", hue_col="adaptation",
                                              figure_col="training", value=value, **kw),
        "by_adaptation": plot_adaptation_grid(df, x_col="model", hue_col="training",
                                              figure_col="adaptation", value=value, **kw),
    }
