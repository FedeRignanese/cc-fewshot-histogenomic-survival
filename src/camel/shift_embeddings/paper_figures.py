"""
paper_figures.py — main-text multipanel figures of the MIDL paper (companion of results_story.py / adapt_strategies.py).

  fig1_adaptation(ms, km_stats, pertgt=None, style=None)      Figure 1  effects of few-shot adaptation (n = 20, 30 % events)
      A ΔC-index, B ΔIBS (adapted − zero-shot) per representation x protocol, 95 % CI with test patients AND
        support sets resampled (= Table 3); C paired Δlog HR (high vs low risk) for MM-PFL per target.
      ms = am.method_summary(tab), km_stats = am.km_risk_groups_methods(...)["stats"]
  fig2_learning_curves(lc, unc_a="0.30", style=None)          Figure 2  effect of target supervision on full fine-tuning
      A absolute C vs support-set size (PFL / MeL / DL, zero-shot dashed); B ΔC vs zero-shot by event fraction x n.
      lc = Exp05 tables/lc_summary_pooled.csv

ALL sizes / spacings / label positions live in the STYLE dict below. Change them either
  * per call:  pf.fig1_adaptation(ms, kmm["stats"], style={"font": {"tick": 11}, "fig1": {"figsize": (6, 5.5)}})
               (only the keys you pass are changed; nested dicts are merged)
  * globally:  pf.STYLE["font"]["tick"] = 11       (every later call)
  * all text at once: style={"font_scale": 1.2}    (multiplies every entry of STYLE["font"])
Style changes are local (rc_context): the notebook style is untouched.
"""
import copy

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import ListedColormap, BoundaryNorm

# ============================================================================= STYLE (every size in one place)
STYLE = {
    "font_scale": 1.0,                 # multiplies every value in "font"
    "font": {                          # points
        "base": 10,                    # default text
        "label": 9.5,                  # axis labels
        "title": 9.5,                  # panel titles (RNA / WSI / MM, Discrimination, ...)
        "tick": 9.5,                   # tick labels (forest plots, Fig. 1C, heatmap rows / columns)
        "lc_tick": 8.5,                # tick labels of the learning-curve panels (Fig. 2A)
        "legend": 9,                   # figure legends
        "letter": 10,                  # panel letters A, B, C
        "cue": 8,                      # 'higher = better', '> 0: adaptation sharpens ...'
        "na": 8,                       # 'n.a.' in the forest plots
        "placeholder": 11,             # placeholder watermark (Fig. 1C)
        "n20": 8,                      # 'n = 20' (Fig. 2A)
        "heat_cell": 8,                # numbers inside the heatmap cells (Fig. 2B)
        "row_label": 10,               # PFL / MeL (Fig. 2B)
        "events": 8,                   # 'events' header above the heatmap rows (Fig. 2B)
        "cbar_tick": 8,                # colour-bar tick labels
        "cbar_label": 9,               # colour-bar label
    },
    "marker": {                        # marker sizes (points)
        "forest": 4.2,                 # Fig. 1A/B point estimate (+ legend)
        "pertgt_dot": 5,               # Fig. 1A/B optional per-target dots (scatter area)
        "dloghr": 4.5,                 # Fig. 1C per-target median
        "dloghr_median": 5.5,          # Fig. 1C 'median over targets'
        "episode_dot": 3,              # Fig. 1C optional per-episode dots (scatter area)
        "lc": 3.2,                     # Fig. 2A curve markers (+ legend)
    },
    "line": {                          # line widths (points)
        "axes": 0.7,                   # spines and ticks
        "forest_ci": 1.4,              # Fig. 1A/B CI bars
        "forest_edge": 1.0,            # Fig. 1A/B marker edge
        "dloghr_iqr": 2.0,             # Fig. 1C IQR bars
        "ref": 0.7,                    # dashed 0 reference lines
        "lc": 1.5,                     # Fig. 2A curves
        "zero_shot": 1.0,              # Fig. 2A dashed zero-shot lines
        "n20": 0.6,                    # Fig. 2A vertical n = 20 line
    },
    "fig1": {
        "figsize": (8, 5.8),           # inches (width, height); the MIDL text block is 6.0 in wide
        "height_ratios": (1.45, 1.0),  # top row (A, B) vs bottom row (C)
        "hspace": 0.42,
        "wspace": 0.15,                # horizontal gap between A and B (fraction of the mean panel width)
        "title_pad": {"A": 6, "B": 6, "C": 6},   # keep A and B equal so their titles sit on one line
        "legend_y": 0.94,              # legend anchor (figure fraction)
        "letter_pos": {"A": (-0.22, 0), "B": (-0.02, 0), "C": (-0.075, 0)},   # (x axes fraction, dy points): on the title line
        "cue_pos": {"A": 1.0, "B": 1.0, "C": (0.99, 0.97)},   # A, B: x (on the title line); C: (x, y) inside the panel
        "c_y_nbins": 8,                # number of y ticks in Fig. 1C (MaxNLocator)
        "forest_x_step": 0.04,         # tick spacing of the forest x axes
        "panel_titles": {"A": "Discrimination", "B": "Prediction error",
                         "C": "Patient-level risk stratification (MM · PFL)"},   # None / {} = old style (letter + title)
        "panel_label_fmt": "{k}. {t}", # e.g. "{k}  {t}" or "{k} | {t}"
        "panel_label_x": {"A": "ticklabels", "B": 0.0},   # left edge of "A. ..." / "B. ...": axes fraction, or
                                       # "ticklabels" = flush with the left edge of A's y tick labels; C always = A
        "panel_label_size": None,      # None = font["title"] (9.5; at 6.5 in, font["letter"] = 10 makes "B. Prediction error" touch its cue)
    },
    "fig3": {                          # fig_protocol_curves (full fine-tuning vs K-step learning curves)
        "figsize": (6.0, 3.6), "hspace": 0.25, "wspace": 0.08, "legend_y": 0.97, "y_nbins": 6,
    },
    "fig2": {
        "figsize": (8, 5.8),
        "height_ratios": (1.0, 1.55),  # A vs B
        "hspace": 0.48,
        "wspace_A": 0.07,
        "wspace_B": 0.10, "hspace_B": 0.12,
        "cbar_width": 0.05,            # colour-bar width relative to one heatmap
        "title_pad": 3,
        "legend_y": 0.96,
        "letter_pos": {"A": (-0.22, 0), "B": (-0.30, 0)},   # (x axes fraction, dy points): on the title line
        "row_label_pos": (-0.32, 0.5), # PFL / MeL: (x, y) in axes fraction of the left heatmap
        "row_label_rotation": 0,       # 90 = vertical (then use x ≈ -0.45)
        "n20_label_x": 8,              # data x of the 'n = 20' text (21 = next to the grey line at n = 20)
        "events_pos": (-0.03, 1.02),
        "panel_titles": {"A": "Adaptation protocols", "B": "Full fine-tuning gains"},   # None / "" = no panel title
        "panel_title_dy": 13,          # points above the modality titles (RNA / WSI / MM)
        "panel_title_x": -0.25,        # left edge of "A. ..." / "B. ..." (axes fraction of the left panel; same for A and B)
        "panel_label_fmt": "{k}. {t}", # e.g. "{k}  {t}" or "{k} | {t}"
        "a_y_nbins": 8,                # number of y ticks in Fig. 2A (MaxNLocator)
    },
}


def _merge(base, upd):
    """Deep-merge upd into a copy of base (only the keys given in upd change)."""
    out = copy.deepcopy(base)
    for k, v in (upd or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _resolve(style):
    S = _merge(STYLE, style)
    S["F"] = {k: v * S["font_scale"] for k, v in S["font"].items()}     # effective font sizes
    return S


def _rc(S):
    F, L = S["F"], S["line"]
    return {"font.size": F["base"], "axes.labelsize": F["label"], "axes.titlesize": F["title"],
            "xtick.labelsize": F["tick"], "ytick.labelsize": F["tick"], "legend.fontsize": F["legend"],
            "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": L["axes"],
            "xtick.major.width": L["axes"], "ytick.major.width": L["axes"], "savefig.dpi": 300,
            "font.family": "DejaVu Sans", "pdf.fonttype": 42}


# ============================================================================= encodings
# learning strategies (initialisations)
SCOL = {"pretrain": "#CD8639", "meta": "#3E8379", "direct": "#93969C"}
SLAB = {"pretrain": "PFL", "meta": "MeL", "direct": "DL"}
SLS = {"pretrain": "-", "meta": "-", "direct": (0, (2, 1.6))}
SMK = {"pretrain": "o", "meta": "o", "direct": "o"}

# adaptation protocols
PCOL = {"head": "#AE417A", "full": "#CD8F3B", "meta": "#3C7C78"}
PMK = {"head": "o", "full": "s", "meta": "^"}
PLAB = {"head": "Head-only", "full": "Full fine-tuning", "meta": "K-step SGD"}

# adaptation-gain heatmaps: 9 binned steps, blue = deterioration, red = improvement, centred on 0
GAIN_COLORS = ["#3565A7", "#6390B9", "#9BBCD3", "#D5E3EE", "#F7F7F7", "#EED5C7", "#DEA48E", "#BF6352", "#A32A31"]
GAIN_CMAP = ListedColormap(GAIN_COLORS)


def gain_norm(vmax):
    """9 equal bins over [-vmax, vmax]; the middle (white) bin is centred on 0."""
    return BoundaryNorm(np.linspace(-vmax, vmax, len(GAIN_COLORS) + 1), GAIN_CMAP.N)


TG = ["TCGA-BRCA", "TCGA-HNSC", "TCGA-KIRC", "TCGA-LUAD", "TCGA-BLCA"]
MODELS = [("RNA_only", "RNA"), ("WSI_only", "WSI"), ("MM", "MM")]
INK = "#222222"


def letter(ax, s, pos, size):
    """Panel letter on the BASELINE of the panel title (same transform as the title, i.e. axes fraction + title pad):
    pos = (x in axes fraction, dy in points above the title baseline). Call AFTER ax.set_title(...)."""
    tr = ax.title.get_transform() + mpl.transforms.ScaledTranslation(0, pos[1] / 72, ax.figure.dpi_scale_trans)
    ax.text(pos[0], ax.title.get_position()[1], s, transform=tr, fontsize=size, fontweight="bold",
            ha="right", va="baseline", clip_on=False)


def _title_cue(ax, x, text, cue):
    """Small italic note on the title baseline, right-aligned at x (axes fraction)."""
    ax.text(x, ax.title.get_position()[1], text, transform=ax.title.get_transform(), ha="right", va="baseline",
            clip_on=False, **cue)


# ============================================================================= Figure 1
ROWS = [("RNA", "PFL"), ("RNA", "MeL"), ("WSI", "PFL"), ("WSI", "MeL"), ("MM", "PFL"), ("MM", "MeL")]
METHODS = ["head", "full", "meta"]
OFF = {"head": 0.30, "full": 0.0, "meta": -0.30}


def _ypos(rows, gap=0.45, step=1.1):
    ypos, y = {}, 0.0
    for i, (m, s) in enumerate(rows):
        if i and rows[i - 1][0] != m:
            y += gap
        ypos[(m, s)] = -y
        y += step
    return ypos


YPOS = _ypos(ROWS)


def forest(ax, pt, metric="C", pertgt=None, ci="pe", S=None):
    """pt: method_summary table. metric 'C' -> dC, 'IBS' -> dIBS. ci='pe': episodes-resampled CI (Table 3)."""
    S = S or _resolve(None)
    F, M, L = S["F"], S["marker"], S["line"]
    col = "dC" if metric == "C" else "dIBS"
    lo, hi = (f"{col}_pe_lo", f"{col}_pe_hi") if ci == "pe" else (f"{col}_lo", f"{col}_hi")
    missing = []
    for (m, s), y0 in YPOS.items():
        rep = f"{m}_{s}"
        for meth in METHODS:
            r = pt[(pt.rep == rep) & (pt.method == meth)]
            yy = y0 + OFF[meth]
            if r.empty:
                missing.append((rep, meth))
                ax.text(0, yy, "n.a.", transform=ax.get_yaxis_transform(), fontsize=F["na"], color="0.6",
                        ha="left", va="center")
                continue
            r = r.iloc[0]
            c = PCOL[meth]
            if pertgt is not None:   # optional per-target means as faint dots
                t = pertgt[(pertgt.rep == rep) & (pertgt.method == meth)]
                ax.scatter(t[col], np.full(len(t), yy), s=M["pertgt_dot"], color=c, alpha=0.35, lw=0, zorder=2)
            ax.plot([r[lo], r[hi]], [yy, yy], color=c, lw=L["forest_ci"], zorder=3, solid_capstyle="butt")
            sig = r[lo] > 0 or r[hi] < 0
            ax.plot(r[col], yy, marker=PMK[meth], ms=M["forest"], mec=c, mew=L["forest_edge"],
                    mfc=c if sig else "white", zorder=4)
    ax.axvline(0, color="0.55", lw=L["ref"], ls=(0, (3, 2)), zorder=1)
    ax.set_ylim(min(YPOS.values()) - 0.6, 0.6)
    ax.margins(x=0.06)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: "0" if abs(v) < 1e-9 else f"{v:+.2f}"))
    return missing


def dloghr_panel(ax, stats, methods=METHODS, targets=TG, show_episodes=False, seed=0, S=None):
    """Paired Δlog HR (adapted − zero-shot) per target x protocol: median over episodes + IQR bar
    (+ shaded column 'median over targets' = median of the per-target medians). stats = kmm['stats']."""
    S = S or _resolve(None)
    M, L = S["marker"], S["line"]
    cols = list(targets) + ["median"]
    w = 0.78 / len(methods)
    off = {m: -0.39 + (i + 0.5) * w for i, m in enumerate(methods)}
    rng = np.random.default_rng(seed)
    med = {m: [] for m in methods}
    for xi, c in enumerate(cols):
        for m in methods:
            if c == "median":
                if med[m]:
                    ax.plot(xi + off[m], np.median(med[m]), PMK[m], ms=M["dloghr_median"], color=PCOL[m],
                            mec="white", mew=0.5, zorder=4)
                continue
            v = stats[(stats.cohort == c) & (stats.method == m) & (stats.model == "adapted")].dlogHR_vs_zs
            v = v[np.isfinite(v)].to_numpy()
            if not v.size:
                continue
            med[m].append(np.median(v))
            xx = xi + off[m]
            if show_episodes:
                ax.scatter(xx + rng.uniform(-0.3, 0.3, v.size) * w, v, s=M["episode_dot"], color=PCOL[m],
                           alpha=0.3, lw=0, zorder=2)
            ax.plot([xx, xx], np.percentile(v, [25, 75]), color=PCOL[m], lw=L["dloghr_iqr"],
                    solid_capstyle="butt", zorder=3)
            ax.plot(xx, np.median(v), PMK[m], ms=M["dloghr"], color=PCOL[m], mec="white", mew=0.5, zorder=4)
    ax.axhline(0, color="0.55", lw=L["ref"], ls=(0, (3, 2)), zorder=1)
    ax.axvspan(len(cols) - 1.5, len(cols) - 0.5, color="0.95", zorder=0)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([c.split("-")[-1] for c in targets] + ["median over\ntargets"])
    ax.set_xlim(-0.55, len(cols) - 0.45)
    ax.tick_params(axis="x", length=0)


def fig1_adaptation(ms, km_stats, pertgt=None, fname=None, placeholder_c=False, style=None):
    """Figure 1. ms = am.method_summary(tab); km_stats = kmm['stats']; pertgt (optional) = per-target means with
    columns rep, method, cohort, dC, dIBS; style = overrides of STYLE. Returns (fig, missing (rep, method) pairs)."""
    S = _resolve(style)
    with mpl.rc_context(_rc(S)):
        return _fig1(ms, km_stats, pertgt, fname, placeholder_c, S)


def _fig1(pt, km_stats, pertgt, fname, placeholder_c, S):
    F, M, L, G = S["F"], S["marker"], S["line"], S["fig1"]
    fig = plt.figure(figsize=G["figsize"])
    gs = fig.add_gridspec(2, 2, height_ratios=G["height_ratios"], hspace=G["hspace"], wspace=G["wspace"])
    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[0, 1], sharey=axA)
    axC = fig.add_subplot(gs[1, :])
    miss = forest(axA, pt, "C", pertgt, S=S); forest(axB, pt, "IBS", pertgt, S=S)
    axA.set_yticks(list(YPOS.values())); axA.set_yticklabels([f"{m} · {s}" for m, s in YPOS])
    plt.setp(axB.get_yticklabels(), visible=False)
    axA.set_xlabel("ΔC-index (adapted − zero-shot)")
    axB.set_xlabel("ΔIBS (adapted − zero-shot)")
    for ax in (axA, axB, axC):
        ax.tick_params(axis="both", labelsize=F["tick"])
    axA.xaxis.set_major_locator(mpl.ticker.MultipleLocator(G["forest_x_step"]))
    axB.xaxis.set_major_locator(mpl.ticker.MultipleLocator(G["forest_x_step"]))
    titles = G.get("panel_titles") or {}
    fmt = G.get("panel_label_fmt", "{k}. {t}")
    old = {"A": "Discrimination", "B": "Prediction error", "C": "Patient-level risk stratification (MM · PFL)"}
    tl = {k: fmt.format(k=k, t=titles[k]) if titles.get(k) else old[k] for k in "ABC"}
    tkw = dict(fontweight="bold", fontsize=G.get("panel_label_size") or F["title"]) if titles else dict(fontweight="bold")
    axA.set_title(tl["A"], loc="left", pad=G["title_pad"]["A"], **tkw)
    axB.set_title(tl["B"], loc="left", pad=G["title_pad"]["B"], **tkw)
    cue = dict(fontsize=F["cue"], color="0.4", style="italic")
    _title_cue(axA, G["cue_pos"]["A"], "higher = better →", cue)
    _title_cue(axB, G["cue_pos"]["B"], "← lower = better", cue)
    dloghr_panel(axC, km_stats, S=S)
    axC.set_ylabel("Δlog HR\n(adapted − zero-shot)")
    axC.yaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=G["c_y_nbins"]))
    axC.set_title(tl["C"], loc="left", pad=G["title_pad"]["C"], **tkw)
    axC.text(*G["cue_pos"]["C"], "> 0: adaptation sharpens separation", transform=axC.transAxes, ha="right", va="top", **cue)
    if placeholder_c:
        axC.text(0.5, 0.5, "PLACEHOLDER DATA — replace with kmm['stats']", transform=axC.transAxes,
                 ha="center", va="center", fontsize=F["placeholder"], color="red", alpha=0.35, fontweight="bold")
    if titles:                   # "A. Discrimination": the title itself carries the letter; A and C share a left edge
        px = G.get("panel_label_x", {})
        xA = px.get("A", "ticklabels")
        if xA == "ticklabels":
            fig.canvas.draw()
            r = fig.canvas.get_renderer()
            x0 = min(t.get_window_extent(r).x0 for t in axA.get_yticklabels() if t.get_text())
            xA = axA.transAxes.inverted().transform((x0, 0))[0]
        axA._left_title.set_x(xA)
        axB._left_title.set_x(px.get("B", 0.0))
        pA, pC = axA.get_position(), axC.get_position()             # figure fractions
        axC._left_title.set_x((pA.x0 + xA * pA.width - pC.x0) / pC.width)
    else:
        for ax, k in ((axA, "A"), (axB, "B"), (axC, "C")):
            letter(ax, k, G["letter_pos"][k], F["letter"])
    h = [Line2D([], [], color=PCOL[m], marker=PMK[m], ms=M["forest"], lw=L["forest_ci"], label=PLAB[m]) for m in METHODS]
    h += [Line2D([], [], color="0.35", marker="o", mfc="white", ms=M["forest"], ls="none", label="95% CI includes 0")]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, G["legend_y"]), ncol=4, frameon=False,
               fontsize=F["legend"], handlelength=1.8, columnspacing=1.2)
    if fname:
        fig.savefig(fname, bbox_inches="tight")
    return fig, miss


# ============================================================================= Figure 2
XS = {"008": 8, "016": 16, "032": 32, "064": 64, "128": 128}
UNC_ROWS = ["0.10", "0.30", "0.50", "0.70", "natural"]          # heatmap rows (bottom -> top is reversed below)
UNC_LAB = {"0.10": "10%", "0.30": "30%", "0.50": "50%", "0.70": "70%", "natural": "natural"}


# Fig. 2A encodings: colour = initialisation, line style + marker = adaptation protocol
PROT_LS = {"full": "-", "meta": (0, (3.5, 2))}          # full fine-tuning solid, K-step dashed
PROT_MK = {"full": "o", "meta": "^"}
DL_STYLE = dict(ls=(0, (3.5, 2)), marker="D", mfc="white")  # direct learning: grey dashed, open diamond
ZS_LS = (0, (1, 1.6))                                       # zero-shot: dotted (not confused with K-step dashes)
REP2MS = {"RNA": "RNA_only", "WSI": "WSI_only", "MM": "MM"}
STRAT2MS = {"PFL": "pretrain", "MeL": "meta", "DL": "direct"}


def table3_points(ms, methods=("meta",)):
    """n = 20 points from the adaptation-methods table (am.method_summary, = Table 3: same test splits and
    checkpoints, 30 % events) in learning-curve format: model, strategy, adaptation, x = 20, cindex_mean.
    Default K-step only: Table 3 episodes come from a different sampler than the learning-curve grid, so adding n = 20
    to the full fine-tuning curves (already sampled at 16 and 32) creates small zig-zags (sampling noise ~0.005)."""
    rows = []
    for _, r in ms.iterrows():
        mod, strat = str(r.rep).split("_", 1)
        if mod in REP2MS and strat in STRAT2MS and r.method in methods:
            rows.append(dict(model=REP2MS[mod], strategy=STRAT2MS[strat], adaptation=r.method, x=20,
                             cindex_mean=r.ad_C))
    return pd.DataFrame(rows)


def cindex_panel(ax, lc, model, unc="0.30", adaptation="full", strategies=("direct", "pretrain", "meta"), n20=True,
                 S=None, protocols=None, extra_points=None):
    """Learning curve of one modality at a fixed event fraction.
    protocols   : adaptation protocols to draw (default (adaptation,)); e.g. ("full", "meta") adds the K-step curves
                  (dashed, triangles) for PFL / MeL. DL is drawn for full fine-tuning only.
    extra_points: optional table3_points(ms) -> adds the n = 20 points of Table 3 to the matching curves
                  (x positions are the real support-set sizes)."""
    S = S or _resolve(None)
    F, M, L = S["F"], S["marker"], S["line"]
    protocols = tuple(protocols or (adaptation,))
    d = lc[(lc.model == model) & (lc.unc_label == unc) & lc.n_label.isin(XS)]
    zs_done = set()
    for p in protocols:
        for s in strategies:
            if s == "direct" and p != "full":
                continue
            dd = d[(d.strategy == s) & (d.adaptation == p)].assign(x=lambda t: t.n_label.map(XS))[["x", "cindex_mean", "cindex_zero_shot"]]
            if extra_points is not None and len(extra_points):
                ex = extra_points[(extra_points.model == model) & (extra_points.strategy == s) & (extra_points.adaptation == p)]
                dd = pd.concat([dd, ex[["x", "cindex_mean"]]], ignore_index=True)
            dd = dd.sort_values("x")
            if dd.empty:
                continue
            c = SCOL[s]
            if s == "direct":
                ax.plot(dd.x, dd.cindex_mean, color=c, lw=L["lc"], ms=M["lc"], mec=c, zorder=2, **DL_STYLE)
            else:
                ax.plot(dd.x, dd.cindex_mean, ls=PROT_LS[p], color=c, lw=L["lc"], marker=PROT_MK[p], ms=M["lc"] + (0.6 if p == "meta" else 0),
                        mfc=c, mec=c, zorder=3)
                zs = dd.cindex_zero_shot.dropna()
                if len(zs) and s not in zs_done:          # zero-shot reference (constant in n), once per initialisation
                    ax.axhline(zs.iloc[0], color=c, lw=L["zero_shot"], ls=ZS_LS, zorder=1)
                    zs_done.add(s)
    if n20:
        ax.axvline(20, color="0.88", lw=L["n20"], zorder=0)
    ax.set_xscale("log", base=2)
    ax.set_xticks(list(XS.values()))
    ax.set_xticklabels([str(v) for v in XS.values()])
    ax.tick_params(axis="both", labelsize=F["lc_tick"])
    ax.minorticks_off()
    ax.set_xlim(6.6, 155)


def gain_heatmap(ax, lc, model, strategy, norm, adaptation="full", annotate=True, S=None):
    S = S or _resolve(None)
    F = S["F"]
    d = lc[(lc.model == model) & (lc.strategy == strategy) & (lc.adaptation == adaptation) & lc.n_label.isin(XS)]
    M = d.pivot_table(index="unc_label", columns="n_label", values="delta_zero_shot").reindex(
        index=UNC_ROWS[::-1], columns=list(XS))
    ax.imshow(M.to_numpy(), cmap=GAIN_CMAP, norm=norm, aspect="auto")
    if annotate:
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M.iat[i, j]
                if np.isfinite(v):
                    dark = abs(v) > norm.boundaries[-3]            # two outermost bins -> white text
                    ax.text(j, i, f"{v:+.2f}".replace("+0.00", "0").replace("-0.00", "0"), ha="center",
                            va="center", fontsize=F["heat_cell"], color="white" if dark else INK)
                else:
                    ax.text(j, i, "–", ha="center", va="center", fontsize=F["heat_cell"], color="0.6")
    ax.set_xticks(range(len(XS)))
    ax.set_xticklabels([str(v) for v in XS.values()])
    ax.set_yticks(range(len(UNC_ROWS)))
    ax.set_yticklabels([UNC_LAB[u] for u in UNC_ROWS[::-1]])
    ax.tick_params(length=0, labelsize=F["tick"])
    for s in ax.spines.values():
        s.set_visible(False)
    return M


def fig2_learning_curves(lc, unc_a="0.30", adaptation="full", vmax=None, fname=None, style=None,
                         protocols=None, extra_points=None):
    """Figure 2. lc = lc_summary_pooled.csv read with dtype={'n_label': str, 'unc_label': str} (all adaptations).
    A: absolute C at event fraction unc_a; B: ΔC vs zero-shot heatmaps (event fraction x n), protocol `adaptation`.
    style = overrides of STYLE. protocols=("full", "meta") adds the K-step curves to A (B stays `adaptation`);
    extra_points = table3_points(ms) adds the n = 20 points of Table 3 to A."""
    S = _resolve(style)
    with mpl.rc_context(_rc(S)):
        return _fig2(lc, unc_a, adaptation, vmax, fname, S, tuple(protocols or (adaptation,)), extra_points)


def _fig2(lc, unc_a, adaptation, vmax, fname, S, protocols=("full",), extra_points=None):
    F, M, L, G = S["F"], S["marker"], S["line"], S["fig2"]
    fig = plt.figure(figsize=G["figsize"])
    outer = fig.add_gridspec(2, 1, height_ratios=G["height_ratios"], hspace=G["hspace"])
    gA = outer[0].subgridspec(1, 3, wspace=G["wspace_A"])
    gB = outer[1].subgridspec(2, 4, width_ratios=[1, 1, 1, G["cbar_width"]], wspace=G["wspace_B"], hspace=G["hspace_B"])
    axA = [fig.add_subplot(gA[0])]
    axA += [fig.add_subplot(gA[i], sharey=axA[0]) for i in (1, 2)]
    for ax, (m, t) in zip(axA, MODELS):
        cindex_panel(ax, lc, m, unc=unc_a, adaptation=adaptation, S=S, protocols=protocols, extra_points=extra_points)
        ax.set_title(t, fontweight="bold", pad=G["title_pad"])
    for ax in axA[1:]:
        plt.setp(ax.get_yticklabels(), visible=False)
    sel = lc[lc.adaptation.isin(protocols) & lc.n_label.isin(XS) & (lc.unc_label == unc_a)]
    ys = [sel.cindex_mean, sel.cindex_zero_shot] + ([extra_points.cindex_mean] if extra_points is not None and len(extra_points) else [])
    lo = min(y.min() for y in ys); hi = max(y.max() for y in ys)
    axA[0].set_ylim(lo - 0.01, hi + 0.012)
    axA[0].set_ylabel("C-index (target test)")
    axA[0].yaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=G["a_y_nbins"]))
    axA[1].set_xlabel(f"support-set size (patients; {UNC_LAB[unc_a]} events)")
    axA[0].text(G["n20_label_x"], hi + 0.01, "n = 20", fontsize=F["n20"], color="0.5", va="top", ha="left")
    # B
    d = lc[(lc.adaptation == adaptation) & (lc.strategy != "direct") & lc.n_label.isin(XS)]
    vmax = vmax or np.ceil(np.nanmax(np.abs(d.delta_zero_shot)) * 100 / 0.9) / 100 * 1.0
    norm = gain_norm(vmax)
    axB = np.empty((2, 3), dtype=object)
    for i, s in enumerate(["pretrain", "meta"]):
        for j, (m, t) in enumerate(MODELS):
            ax = fig.add_subplot(gB[i, j])
            gain_heatmap(ax, lc, m, s, norm, adaptation=adaptation, S=S)
            axB[i, j] = ax
            if i == 0:
                ax.set_title(t, fontweight="bold", pad=G["title_pad"])
                plt.setp(ax.get_xticklabels(), visible=False)
            if j:
                plt.setp(ax.get_yticklabels(), visible=False)
        rot = G["row_label_rotation"]
        axB[i, 0].set_ylabel(SLAB[s], color=SCOL[s], fontweight="bold", fontsize=F["row_label"], rotation=rot,
                             ha="right" if rot == 0 else "center", va="center")
        axB[i, 0].yaxis.set_label_coords(*G["row_label_pos"])
    axB[1, 1].set_xlabel("support-set size (patients)")
    axB[0, 0].text(*G["events_pos"], "events", transform=axB[0, 0].transAxes, ha="right", va="bottom",
                   fontsize=F["events"], color="0.35")
    cax = fig.add_subplot(gB[:, 3])
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=GAIN_CMAP), cax=cax)
    cb.set_ticks([-vmax, 0, vmax])
    cb.set_ticklabels([f"−{vmax:.2f}\nworse", "0", f"+{vmax:.2f}\nbetter"])
    cb.outline.set_visible(False)
    cax.tick_params(axis="y", length=0, labelsize=F["cbar_tick"])
    cb.set_label("ΔC-index vs zero-shot", fontsize=F["cbar_label"])
    titles = G.get("panel_titles") or {}
    dy = G.get("panel_title_dy", 0) if any(titles.values()) else 0
    for ax, k in ((axA[0], "A"), (axB[0, 0], "B")):
        if titles.get(k):        # "A. Adaptation protocols": one left-aligned bold label, same x for A and B
            tr = ax.title.get_transform() + mpl.transforms.ScaledTranslation(0, dy / 72, fig.dpi_scale_trans)
            ax.text(G.get("panel_title_x", -0.25), ax.title.get_position()[1],
                    G.get("panel_label_fmt", "{k}. {t}").format(k=k, t=titles[k]), transform=tr, ha="left",
                    va="baseline", fontsize=F["letter"], fontweight="bold", clip_on=False)
        else:                    # letter only
            letter(ax, k, G["letter_pos"][k], F["letter"])
    PN = {"full": "Full", "meta": "K-step"}
    h = [Line2D([], [], color=SCOL[s], ls=PROT_LS[p], lw=L["lc"], marker=PROT_MK[p], ms=M["lc"], label=f"{SLAB[s]} · {PN[p]}")
         for s in ["pretrain", "meta"] for p in protocols]
    h += [Line2D([], [], color=SCOL["direct"], lw=L["lc"], ms=M["lc"], mec=SCOL["direct"], label="DL · Full", **DL_STYLE),
          Line2D([], [], color="0.35", ls=ZS_LS, lw=L["zero_shot"], label="zero-shot")]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, G["legend_y"]), ncol=G.get("legend_ncol", 4), frameon=False,
               fontsize=F["legend"], handlelength=2.2, columnspacing=1.2)
    if fname:
        fig.savefig(fname, bbox_inches="tight")
    return fig



# ============================================================================= K-step vs full fine-tuning (learning curves)
def paired_methods(long, a="meta", b="full", unc="0.30", strategies=("pretrain", "meta")):
    """Episode-level paired contrast of two adaptation protocols on the SAME (target, rep, episode) support sets.

    long : Exp05 tables/lc_episodes_long.csv (dtype n_label/unc_label = str), with both protocols collected.
    Returns one row per (model, strategy, n_label): mean C of a and b, d = C(a) − C(b) averaged over targets
    (equal weight), se_targets of d, frac_a_better (share of paired episodes with C(a) > C(b)), n_targets, n_pairs.
    """
    keys = ["model", "strategy", "target", "n_label", "unc_label", "rep", "episode"]
    d = long[(long.unc_label == unc) & long.strategy.isin(strategies) & long.n_label.isin(XS)]
    A = d[d.adaptation == a][keys + ["cindex"]].rename(columns={"cindex": "c_a"})
    B = d[d.adaptation == b][keys + ["cindex"]].rename(columns={"cindex": "c_b"})
    m = A.merge(B, on=keys, how="inner")
    if m.empty:
        raise ValueError(f"no paired episodes for {a} vs {b} at unc={unc}: collect both protocols first")
    m["d"] = m.c_a - m.c_b
    per_t = m.groupby(["model", "strategy", "n_label", "target"]).agg(c_a=("c_a", "mean"), c_b=("c_b", "mean"),
                                                                       d=("d", "mean"), win=("d", lambda x: (x > 0).mean()),
                                                                       n=("d", "size")).reset_index()
    out = per_t.groupby(["model", "strategy", "n_label"]).agg(
        c_a=("c_a", "mean"), c_b=("c_b", "mean"), d=("d", "mean"),
        se_targets=("d", lambda x: x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan),
        frac_a_better=("win", "mean"), n_targets=("target", "nunique"), n_pairs=("n", "sum")).reset_index()
    out.attrs.update(a=a, b=b, unc=unc)
    return out


def protocol_panel(ax, lc, model, strategy, unc="0.30", protocols=("full", "meta"), err=True, S=None):
    """ΔC vs zero-shot against support-set size for several adaptation protocols (Fig. 1 protocol colours),
    one modality x initialisation. err: ± 1.96 SE over targets (between-target spread, descriptive)."""
    S = S or _resolve(None)
    M, L = S["marker"], S["line"]
    d = lc[(lc.model == model) & (lc.strategy == strategy) & (lc.unc_label == unc) & lc.n_label.isin(XS)]
    for p in protocols:
        dd = d[d.adaptation == p].assign(x=lambda t: t.n_label.map(XS)).sort_values("x")
        if dd.empty:
            continue
        c = PCOL[p]
        if err and "delta_zero_shot_se_targets" in dd:
            ax.fill_between(dd.x, dd.delta_zero_shot - 1.96 * dd.delta_zero_shot_se_targets,
                            dd.delta_zero_shot + 1.96 * dd.delta_zero_shot_se_targets, color=c, alpha=0.15, lw=0)
        ax.plot(dd.x, dd.delta_zero_shot, color=c, lw=L["lc"], marker=PMK[p], ms=M["lc"] + 0.8, zorder=3)
    ax.axhline(0, color="0.55", lw=L["ref"], ls=(0, (3, 2)), zorder=1)
    ax.axvline(20, color="0.88", lw=L["n20"], zorder=0)
    ax.set_xscale("log", base=2)
    ax.set_xticks(list(XS.values())); ax.set_xticklabels([str(v) for v in XS.values()])
    ax.minorticks_off(); ax.set_xlim(6.6, 155)


def fig_protocol_curves(lc, unc="0.30", protocols=("full", "meta"), strategies=("pretrain", "meta"), err=True,
                        fname=None, style=None):
    """Learning curves of the adaptation gain for several protocols (default full fine-tuning vs K-step SGD):
    rows = initialisation (PFL, MeL), columns = modality. y = ΔC-index vs zero-shot (0 = keeps the zero-shot model).
    lc = lc_summary_pooled.csv with every protocol collected. Uses STYLE['font'/'marker'/'line'] + STYLE['fig3']."""
    S = _resolve(style)
    with mpl.rc_context(_rc(S)):
        F, G = S["F"], S["fig3"]
        fig, axes = plt.subplots(len(strategies), len(MODELS), figsize=G["figsize"], sharex=True, sharey=True,
                                 squeeze=False, gridspec_kw=dict(hspace=G["hspace"], wspace=G["wspace"]))
        for i, s in enumerate(strategies):
            for j, (m, t) in enumerate(MODELS):
                protocol_panel(axes[i, j], lc, m, s, unc=unc, protocols=protocols, err=err, S=S)
                if i == 0:
                    axes[i, j].set_title(t, fontweight="bold", pad=4)
            axes[i, 0].set_ylabel(f"{SLAB[s]}\nΔC-index vs zero-shot", color=SCOL[s])
        axes[0, 0].yaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=G["y_nbins"]))
        axes[-1, 1].set_xlabel(f"support-set size (patients; {UNC_LAB[unc]} events)")
        h = [Line2D([], [], color=PCOL[p], marker=PMK[p], ms=S["marker"]["lc"] + 0.8, lw=S["line"]["lc"], label=PLAB[p])
             for p in protocols]
        if err:
            h.append(mpl.patches.Patch(color="0.6", alpha=0.3, label="± 1.96 SE over targets"))
        fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, G["legend_y"]), ncol=len(h), frameon=False,
                   fontsize=F["legend"])
        axes[0, -1].text(0.98, 0.97, "> 0: better than zero-shot", transform=axes[0, -1].transAxes, ha="right",
                         va="top", fontsize=F["cue"], color="0.4", style="italic")
        if fname:
            fig.savefig(fname, bbox_inches="tight")
    return fig
