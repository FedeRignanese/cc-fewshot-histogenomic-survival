"""Plots for the representation-level shift diagnostics (style follows domain_shift_diagnostics.ipynb)."""
import matplotlib as mpl
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

DIV = LinearSegmentedColormap.from_list("div", ["#c95a5a", "#f7f7f7", "#4f9fd1"], N=256)
STRAT_COLORS = {"random": "tab:blue", "DL": "tab:blue", "direct": "tab:blue", "PFL": "tab:orange",
                "pretrain": "tab:orange", "MeL": "yellowgreen", "meta": "yellowgreen", "input": "0.45"}
short = lambda c: str(c).replace("TCGA-", "")


# ----------------------------------------------------------------------------- representation style
# colour = learning strategy, marker = modality / layer
STRATEGY_COLORS = {"direct": "tab:blue", "pretrain": "tab:orange", "meta": "yellowgreen",   # MeL, mixed sampling
                   "meta_bc": "tab:green",                                                  # MeL, by-cohort sampling
                   "pretrain_meta": "tab:red", "input": "0.45"}
STRATEGY_LABELS = {"direct": "DL", "pretrain": "PFL", "meta": "MeL (MIX)", "meta_bc": "MeL (BC)",
                   "pretrain_meta": "MePFL", "input": "input (no model)"}
MODEL_SHORT = {"RNA_only": "RNA", "WSI_only": "WSI", "MM": "MM", "MM_Contrastive": "MM contr.", "input": "input"}
MAIN_MARKER = {"RNA_only": "o", "WSI_only": "s", "MM": "D", "MM_Contrastive": "P"}
BRANCH_MARKER = {("MM", "rna_emb"): "v", ("MM", "wsi_emb"): "^",
                 ("MM_Contrastive", "rna_emb"): "<", ("MM_Contrastive", "wsi_emb"): ">",
                 ("input", "rna_input"): "H", ("input", "wsi_input"): "d"}
MAIN_LAYER = {"RNA_only": "rna_emb", "WSI_only": "wsi_emb", "MM": "fused", "MM_Contrastive": "fused"}
EXTRA_MARKERS = {"head_hidden": "X", "rna_hidden": "8", "wsi_patch": "p", "risk": "*"}


def strategy_key(strategy, sampling=None, name=""):
    """'meta' + by-cohort sampling (from the run config, or 'BC' in the representation name) -> 'meta_bc'."""
    if strategy == "meta" and (str(sampling).lower() in ("by_cohort", "bc") or "BC" in str(name).split("|")[-1]):
        return "meta_bc"
    return strategy


def rep_style(model, strategy, layer, sampling=None, name=""):
    """(colour, marker, strategy key, marker-group label) of one representation."""
    key = strategy_key(strategy, sampling, name)
    color = STRATEGY_COLORS.get(key, "0.3")
    if (model, layer) in BRANCH_MARKER:
        marker = BRANCH_MARKER[(model, layer)]
    elif MAIN_LAYER.get(model) == layer:
        marker = MAIN_MARKER.get(model, "o")
    else:
        marker = EXTRA_MARKERS.get(layer, "h")
    group = f"{MODEL_SHORT.get(model, model)} · {layer}"
    return color, marker, key, group


def _infer_rep_columns(df):
    """Fill model / strategy / layer from labels like 'MM|PFL [rna_emb]' when the columns are missing."""
    df = df.copy()
    mod_of = {"RNA": "RNA_only", "WSI": "WSI_only", "MM": "MM", "MMC": "MM_Contrastive"}
    strat_of = {"DL": "direct", "PFL": "pretrain", "MeL": "meta", "MePFL": "pretrain_meta"}
    for i, r in df.iterrows():
        lab = str(r["representation"])
        if "input" in lab.lower():
            m, s_, l = "input", "input", ("rna_input" if "RNA" in lab else "wsi_input")
        else:
            head, _, br = lab.partition(" [")
            mp, _, sp_ = head.partition("|")
            m = mod_of.get(mp, mp); s_ = strat_of.get(sp_.split("-")[0], sp_)
            l = br.rstrip("]") if br else MAIN_LAYER.get(m, "")
        for col, v in (("model", m), ("strategy", s_), ("layer", l)):
            if col not in df or pd.isna(df.at[i, col]):
                df.at[i, col] = v
    if "sampling" not in df:
        df["sampling"] = None
    return df


def apply_figure_style(sizes=(10, 9, 8)):
    base, mid, small = sizes
    mpl.rcParams.update({"figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight",
                         "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": base,
                         "axes.labelsize": base, "xtick.labelsize": small, "ytick.labelsize": small,
                         "legend.fontsize": mid, "legend.frameon": False, "font.size": mid})


def hm_annot(mat, ax, cmap="rocket_r", vmin=None, vmax=None, center=None, fmt="{:.2f}", fontsize=9,
             bold_diag=False, cbar_label=None):
    """Heatmap with per-cell labels coloured by background luminance."""
    data = mat.astype(float)
    sns.heatmap(data, annot=False, mask=data.isna(), cmap=cmap, vmin=vmin, vmax=vmax, center=center, ax=ax,
                linewidths=0.5, linecolor="white", cbar_kws={"shrink": 0.7, "label": cbar_label})
    qm = ax.collections[0]
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data.iat[i, j]
            if pd.isna(v):
                continue
            r, g, b, _ = qm.cmap(qm.norm(v))
            light = (0.2126 * r + 0.7152 * g + 0.0722 * b) >= 0.5
            ax.text(j + 0.5, i + 0.5, fmt.format(v), ha="center", va="center", fontsize=fontsize,
                    color="0.1" if light else "white",
                    fontweight="bold" if (bold_diag and data.index[i] == data.columns[j]) else "normal",
                    path_effects=[pe.withStroke(linewidth=1.2, foreground="white" if light else "0.15")])
    ax.set_xticklabels([short(t.get_text()) for t in ax.get_xticklabels()], rotation=35, ha="right")
    ax.set_yticklabels([short(t.get_text()) for t in ax.get_yticklabels()], rotation=0)
    return ax


def plot_km(M, targets, ax=None, palette=None):
    from lifelines import KaplanMeierFitter
    ax = ax or plt.subplots(figsize=(7.5, 5))[1]
    palette = palette or dict(zip(M["names"], sns.color_palette("tab20", len(M["names"]))))
    kmf = KaplanMeierFitter()
    for c in M["names"]:
        s = M["surv"][c]
        kmf.fit(s["time"], s["event"], label=short(c) + (" ★" if c in targets else ""))
        kmf.plot_survival_function(ax=ax, ci_show=False, lw=2.6 if c in targets else 1.0, color=palette[c],
                                   alpha=1 if c in targets else 0.45)
    ax.set(title="Kaplan–Meier by cohort (★ = target)", xlabel="time (days)", ylabel="survival probability")
    ax.legend(fontsize=7, ncol=2)
    return ax


def plot_embedding_grid(Ms, targets, method="umap", seed=0, point=6):
    """rows = representations, columns = targets: target (red) over the source pool (grey)."""
    def emb2d(X):
        if method == "umap":
            try:
                import umap
                return umap.UMAP(random_state=seed).fit_transform(X)
            except Exception as e:
                print("umap unavailable -> PCA:", type(e).__name__)
        return X[:, :2]
    names = list(Ms)
    fig, axes = plt.subplots(len(names), len(targets), figsize=(2.6 * len(targets), 2.5 * len(names)),
                             squeeze=False)
    for i, n in enumerate(names):
        M = Ms[n]
        E = emb2d(M["X"])
        src = np.isin(M["labels"], M["source_names"])
        for j, tgt in enumerate(targets):
            ax = axes[i, j]
            ax.scatter(E[src, 0], E[src, 1], s=point, c="lightgrey", alpha=0.5, lw=0)
            m = M["labels"] == tgt
            ax.scatter(E[m, 0], E[m, 1], s=point + 6, c="crimson", edgecolor="k", lw=0.2)
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(short(tgt))
            if j == 0:
                ax.set_ylabel(n, fontsize=8)
    fig.tight_layout()
    return fig


def plot_covariate_heatmaps(mats, title=""):
    fig, axes = plt.subplots(1, 3, figsize=(17, 6.5))
    for ax, (k, lab, vmin, vmax) in zip(axes, [("auc", "domain AUC (0.5 = mixed)", 0.5, 1.0),
                                               ("mmd", "MMD (RBF)", None, None), ("frechet", "Fréchet", None, None)]):
        hm_annot(mats[k], ax, vmin=vmin, vmax=vmax)
        ax.set(title=f"{title} {lab}", xlabel="target", ylabel="source")
    fig.tight_layout()
    return fig


def plot_square(mat, targets, title, kind="transfer"):
    """Transfer C-index matrix (center 0.5) or signature correlation (center 0); target columns boxed."""
    fig, ax = plt.subplots(figsize=(0.62 * len(mat) + 2.4, 0.55 * len(mat) + 1.8))
    if kind == "transfer":
        hm_annot(mat, ax, cmap=DIV, center=0.5, vmin=0.35, vmax=0.75, bold_diag=True, cbar_label="C-index")
        ax.set(xlabel="evaluation cohort", ylabel="training cohort")
    else:
        hm_annot(mat, ax, cmap=DIV, center=0, vmin=-1, vmax=1, cbar_label="correlation")
    for tgt in targets:
        if tgt in mat.columns:
            j = mat.columns.get_loc(tgt)
            ax.add_patch(Rectangle((j, 0), 1, len(mat), fill=False, edgecolor="#AF0000", lw=2.5))
    ax.set_title(title, loc="left")
    fig.tight_layout()
    return fig


def plot_metric_panels(summary, metrics, rep_order=None, ncols=4, refs=None, title="", reps=None):
    """
    summary: long table with columns representation, target, <metrics> (+ model, strategy, layer, sampling;
    inferred from labels like 'MM|PFL [rna_emb]' when missing). One panel per metric, x = target,
    one point per representation: colour = learning strategy, marker = modality / layer.
    reps: optional subset of representations to show.
    """
    d0 = _infer_rep_columns(summary)
    if reps is not None:
        d0 = d0[d0["representation"].isin(reps)]
    info = d0.drop_duplicates("representation").set_index("representation")
    style = {r: rep_style(i["model"], i["strategy"], i["layer"], i.get("sampling"), r) for r, i in info.iterrows()}
    strat_order = list(STRATEGY_COLORS)
    groups = list(dict.fromkeys(g for _, _, _, g in style.values()))
    reps_ = rep_order or sorted(style, key=lambda r: (groups.index(style[r][3]), strat_order.index(style[r][2])
                                                      if style[r][2] in strat_order else 99))
    tgts = list(dict.fromkeys(d0["target"]))
    nrows = int(np.ceil(len(metrics) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.8 * ncols, 3.0 * nrows), squeeze=False)
    width = min(0.8, 0.06 * len(reps_))
    off = np.linspace(-width / 2, width / 2, len(reps_)) if len(reps_) > 1 else [0.0]
    for ax, m in zip(axes.flat, metrics):
        for k, r in enumerate(reps_):
            d = d0[d0["representation"] == r].set_index("target").reindex(tgts)
            if m not in d:
                continue
            c, mk, _, _ = style[r]
            ax.scatter(np.arange(len(tgts)) + off[k], d[m], color=c, marker=mk, s=34, zorder=3,
                       edgecolor="k", lw=0.35)
        if refs and m in refs:
            ax.axhline(refs[m], color="0.4", ls="--", lw=0.8)
        for x in np.arange(len(tgts) - 1) + 0.5:
            ax.axvline(x, color="0.9", lw=0.6, zorder=0)
        ax.set_xticks(range(len(tgts))); ax.set_xticklabels([short(t) for t in tgts], rotation=30)
        ax.set_title(m, loc="left"); ax.yaxis.grid(True, lw=0.4, alpha=0.6); ax.set_axisbelow(True)
    for ax in list(axes.flat)[len(metrics):]:
        ax.axis("off")
    from matplotlib.lines import Line2D
    used_s = [k for k in strat_order if any(v[2] == k for v in style.values())]
    h_s = [Line2D([], [], ls="none", marker="o", ms=7, mfc=STRATEGY_COLORS[k], mec="k", mew=0.4,
                  label=STRATEGY_LABELS.get(k, k)) for k in used_s]
    mk_of = {g: next(v[1] for v in style.values() if v[3] == g) for g in groups}
    h_m = [Line2D([], [], ls="none", marker=mk_of[g], ms=7, mfc="0.75", mec="k", mew=0.4, label=g) for g in groups]
    leg1 = fig.legend(handles=h_s, title="learning strategy", loc="upper left", bbox_to_anchor=(1.0, 0.95))
    fig.add_artist(leg1)
    fig.legend(handles=h_m, title="modality · layer", loc="upper left",
               bbox_to_anchor=(1.0, 0.95 - 0.06 * (len(h_s) + 2) / max(nrows, 1)))
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


def plot_probe(probe_long, rep_order=None, title=""):
    """
    probe_long: columns representation, target, split, zero_shot, few_scratch, few_prior, full_target.
    One panel per target; per representation the four linear-probe quantities (mean ± SD over splits).
    """
    cols = [("zero_shot", "zero-shot (source fit)", "o"), ("few_scratch", "few-shot from scratch (~DL)", "s"),
            ("few_prior", "few-shot with source prior (~PFL+adapt)", "D"), ("full_target", "full target train", "^")]
    colors = dict(zip([c[0] for c in cols], ["0.25", "tab:blue", "tab:orange", "tab:green"]))
    reps = rep_order or list(dict.fromkeys(probe_long["representation"]))
    tgts = list(dict.fromkeys(probe_long["target"]))
    fig, axes = plt.subplots(1, len(tgts), figsize=(3.3 * len(tgts), 3.6), sharey=True, squeeze=False)
    for ax, tgt in zip(axes[0], tgts):
        d = probe_long[probe_long["target"] == tgt]
        for k, (c, lab, mk) in enumerate(cols):
            g = d.groupby("representation")[c].agg(["mean", "std"]).reindex(reps)
            x = np.arange(len(reps)) + (k - 1.5) * 0.17
            ax.errorbar(x, g["mean"], yerr=g["std"], fmt=mk, color=colors[c], ms=4.5, capsize=2, lw=1,
                        label=lab if tgt == tgts[0] else None)
        ax.axhline(0.5, color="0.5", ls=":", lw=0.8)
        ax.set_xticks(range(len(reps))); ax.set_xticklabels(reps, rotation=40, ha="right", fontsize=7)
        ax.set_title(short(tgt), loc="left"); ax.yaxis.grid(True, lw=0.4, alpha=0.6)
    axes[0, 0].set_ylabel("C-index (target test, linear probe)")
    fig.legend(loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06))
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


def plot_donors(donor_long, title=""):
    """donor_long: representation, target, source, fraction. Stacked bars per (target, representation)."""
    tgts = list(dict.fromkeys(donor_long["target"]))
    reps = list(dict.fromkeys(donor_long["representation"]))
    srcs = list(dict.fromkeys(donor_long["source"]))
    pal = dict(zip(srcs, sns.color_palette("tab10", len(srcs))))
    fig, axes = plt.subplots(1, len(tgts), figsize=(2.9 * len(tgts), 3.4), sharey=True, squeeze=False)
    for ax, tgt in zip(axes[0], tgts):
        d = donor_long[donor_long["target"] == tgt].pivot_table(index="representation", columns="source",
                                                                values="fraction").reindex(reps)[srcs].fillna(0)
        bottom = np.zeros(len(d))
        for s in srcs:
            ax.bar(range(len(d)), d[s], bottom=bottom, color=pal[s], label=short(s) if tgt == tgts[0] else None,
                   width=0.8)
            bottom += d[s].values
        ax.set_xticks(range(len(d))); ax.set_xticklabels(reps, rotation=40, ha="right", fontsize=7)
        ax.set_title(short(tgt), loc="left")
    axes[0, 0].set_ylabel("fraction of k nearest source patients")
    fig.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), title="source cohort")
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


def plot_gap_scatter(df, x_cols, y_col, hue="model", label="target", ncols=4, title=None):
    """Performance gap (y) vs shift metrics (x), one panel per metric, Spearman rho in the title."""
    from scipy.stats import spearmanr
    nrows = int(np.ceil(len(x_cols) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.5 * ncols, 3.1 * nrows), squeeze=False)
    levels = list(dict.fromkeys(df[hue])) if hue in df else [None]
    pal = dict(zip(levels, sns.color_palette("Set2", len(levels))))
    for ax, x in zip(axes.flat, x_cols):
        d = df[[x, y_col] + ([hue] if hue in df else []) + ([label] if label in df else [])].dropna(subset=[x, y_col])
        for lv in levels:
            s = d if lv is None else d[d[hue] == lv]
            ax.scatter(s[x], s[y_col], color=pal[lv], s=30, edgecolor="k", lw=0.3, label=lv)
            if label in s:
                for _, r in s.iterrows():
                    ax.annotate(short(r[label]), (r[x], r[y_col]), fontsize=6, xytext=(2, 2), textcoords="offset points")
        rho = spearmanr(d[x], d[y_col])[0] if len(d) >= 4 else np.nan
        ax.axhline(0, color="0.5", ls="--", lw=0.8)
        ax.set(xlabel=x, ylabel=y_col if ax in axes[:, 0] else "")
        ax.set_title(f"ρ = {rho:+.2f} (n={len(d)})", loc="left")
    for ax in list(axes.flat)[len(x_cols):]:
        ax.axis("off")
    if hue in df:
        h, l = axes.flat[0].get_legend_handles_labels()
        fig.legend(h, l, loc="center left", bbox_to_anchor=(1.0, 0.5), title=hue)
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.94))
    else:
        fig.tight_layout()
    return fig
