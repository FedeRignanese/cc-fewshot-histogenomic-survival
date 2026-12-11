"""
adapt_strategies.py — compare the target-ADAPTATION methods (head / full / meta) of every representation.
Display names: METHOD_NAME / mname() — the 'meta' method (K SGD steps = Reptile inner loop) is shown as 'K-step'.

Companion of results_story.py (same folder: project/src/camel/shift_embeddings/). Everything is read from the
runs' saved outputs (test_predictions.pkl, test_results.pkl, bootstrap_replicates_B<B>_seed<seed>.npz) through
results_story.adaptation_delta_ci; no C-index is recomputed when load_only=True.

Design
------
* One experiment folder per adaptation method (scripts/run_experiments/survival/run/experiments/Exp04b*.sh):
      head -> Exp04b        full -> Exp04b_full        meta -> Exp04b_meta  (MeL checkpoints only)
  `load_method_runs` reads them all into one table with a column adaptation_method (from test_results.pkl) and
  checks it against the folder (exp_method).
* The trainer uses the same seeds for every method (split seed 333 + r, episode sampling seed 333 + r,
  torch.manual_seed per episode), so for one checkpoint and target the zero-shot model, the test rows and the
  20-patient episodes are IDENTICAL across methods: `check_zero_shot` verifies this (c_base equal across methods).
* Method contrasts (e.g. full − head) are therefore paired at the patient AND at the episode level: they reuse
  results_story.delta_table(kind='models', contrast='adapted') on a relabelled table (rep -> '<rep>@<method>'), so
  ΔC and ΔIBS, both intervals (episodes fixed / resampled) and the pooling over targets are exactly those of §1b.
  As c_base is shared, 'adapted' and 'gain' contrasts coincide.
* Pooled numbers compare methods on the SAME targets (common_targets=True): a method that is missing a target is
  not averaged over a different set of cohorts.

Figures
-------
  plot_methods_pooled      A absolute C (zero-shot + every method), B ΔC (adapted − zero-shot), C ΔIBS, per rep
  plot_method_slopes       per rep: zero-shot -> head -> full (-> meta), one line per target + pooled
  plot_methods_by_target   per rep: zero-shot and adapted C of every method per target, 95 % CI
  plot_method_contrast_heatmap   ΔC of each method pair per rep x target (bold = CI excludes 0)
  plot_episode_pairs       per rep: adapted C of method b vs a on the SAME episode (paired scatter)
  (+ results_story.plot_delta on the output of method_contrasts: forest plot of ΔC | ΔIBS between methods)

Kaplan–Meier risk stratification (high vs low predicted risk, one representation, default MM_PFL)
  km_risk_groups / plot_km_risk_groups          one method: per target, zero-shot (full) vs adapted (dashed) KM
  km_check                   recomputes the slide-level C of the predictions used and compares it with tab
  km_risk_groups_methods / km_methods_table     every adaptation method of the same checkpoint (+ zero-shot check)
  plot_km_methods_grid       rows = targets, columns = methods: the KM of each method next to the zero-shot one
  plot_km_methods_separation HR high vs low, ΔRMST and Δlog HR vs zero-shot per target x method (episodes as dots)
  plot_km_methods_gap        S_low(t) − S_high(t) per target, zero-shot + every method overlaid
"""
import os
import warnings

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FuncFormatter

import seaborn as sns

from scipy.stats import norm

try:                                    # same module object as the notebook's `rs` (keeps rs.MK edits, reloads)
    from camel.shift_embeddings import results_story as rs
except ImportError:                     # pragma: no cover
    import results_story as rs

# ----------------------------------------------------------------------------- constants
METHODS = ("head", "full", "meta")
METHOD_LABEL = {"head": "head (survival head only, frozen encoders)",
                "full": "full fine-tuning (all parameters)",
                "meta": "K-step (K SGD steps = Reptile inner loop)"}
# display name of each method in figures and display tables; the data key stays "meta" (run tables, configs, tests)
METHOD_NAME = {"head": "head", "full": "full", "meta": "K-step"}


def mname(m):
    """Display name of adaptation method `m` ('meta' -> 'K-step'); unknown methods are returned unchanged."""
    return METHOD_NAME.get(m, m)

MCOL = {"head": "#7B3294", "full": "#E08214", "meta": "#1B7837"}       # method colours (purple / amber / green)
MMK = {"head": "o", "full": "s", "meta": "^"}                          # method markers (redundant with colour)
META_STRATEGIES = ("PFL","MeL", "PFL+MeL")                                   # strategies evaluated with 'meta'
DEFAULT_EXPS = {"head": "Exp04b", "full": "Exp04b_full", "meta": "Exp04b_meta"}
METHOD_PAIRS = (("full", "head"), ("meta", "head"), ("meta", "full"))
REP_ORDER = ["RNA_DL", "RNA_PFL", "RNA_MeL", "WSI_DL", "WSI_PFL", "WSI_MeL", "MM_DL", "MM_PFL", "MM_MeL",
             "MMcontr_DL", "MMcontr_PFL", "MMcontr_MeL"]
MOD_LABEL = {"RNA": "RNA", "WSI": "WSI", "MM": "WSI+RNA", "MMcontr": "WSI+RNA contr."}


def applicable(rep, method):
    """True if `method` is part of the design for `rep` ('meta' only for meta-learned checkpoints)."""
    return method != "meta" or rep.split("_", 1)[1] in META_STRATEGIES


def _reps(tab, reps=None):
    present = set(tab.rep.dropna())
    return [r for r in (reps or REP_ORDER) if r in present] + ([] if reps else sorted(present - set(REP_ORDER)))


def _select(tab, level, method, reps):
    """results_story.fig1_table for one method (raises on duplicate runs), without the 'missing run' warnings
    (coverage() reports them once)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t = tab[tab.adaptation_method == method]
        if t.empty:
            return t.iloc[:0]
        return rs.fig1_table(t, level=level, adaptation_method=method, reps=reps).reset_index()


def _pool(d, col, se, alpha):
    """Equal-weight pooling over targets (results_story._pool_rows) on the rows where both col and se exist."""
    d = d.dropna(subset=[col, se])
    return rs._pool_rows(d, col, se, alpha) if len(d) else (np.nan,) * 4


# ----------------------------------------------------------------------------- loading / checks
def load_method_runs(runs_root, exps=DEFAULT_EXPS, n_boot=500, seed=333, label_fn=None, load_only=True, **kw):
    """
    adaptation_delta_ci over the experiment folder of every adaptation method, concatenated.

    Args:
        runs_root : the experiments/FixedCohorts tree.
        exps      : {adaptation method: experiment folder (--basename)}; pattern '**/<exp>/**/results/test_predictions.pkl'.
        n_boot, seed, label_fn, load_only, **kw : passed to results_story.adaptation_delta_ci (n_null=0).
    Returns:
        DataFrame (adaptation_delta_ci columns + exp, exp_method). attrs['missing_replicates'] lists every run left
        out for lack of a replicate file. Warns if a run's adaptation_method differs from its folder's method, or if
        'meta' was run on a representation that is not meta-learned.
    """
    parts, missing = [], []
    for m, exp in exps.items():
        pat = f"**/{exp}/**/results/test_predictions.pkl"
        try:
            t = rs.adaptation_delta_ci(runs_root, n_boot=n_boot, seed=seed, pattern=pat, label_fn=label_fn,
                                       load_only=load_only, n_null=0, **kw)
        except FileNotFoundError as e:
            warnings.warn(f"[{m}] no usable run in {exp}: {e}")
            continue
        missing += [f"{exp}: {x}" for x in t.attrs.get("missing_replicates", [])]
        t = t.assign(exp=exp, exp_method=m)
        bad = t[t.adaptation_method != m].drop_duplicates("run")
        if len(bad):
            warnings.warn(f"{len(bad)} run(s) in {exp} were adapted with another method than '{m}' "
                          f"(kept under their own adaptation_method):\n" +
                          bad[["run", "adaptation_method"]].to_string(index=False))
        parts.append(t)
    if not parts:
        raise FileNotFoundError(f"no run found under {runs_root} for any of {exps}")
    tab = rs._check_run_labels(pd.concat(parts, ignore_index=True), where="load_method_runs")   # across folders too
    na = tab[[not applicable(r, m) for r, m in zip(tab.rep.fillna("?_?"), tab.adaptation_method)]].drop_duplicates("run")
    if len(na):
        warnings.warn(f"{len(na)} run(s) use 'meta' on a non-meta-learned representation:\n"
                      + na[["rep", "cohort", "run"]].to_string(index=False))
    tab.attrs["missing_replicates"] = missing
    return tab


def coverage(tab, level="slide", reps=None, methods=METHODS):
    """Number of target cohorts with a run, per representation (rows) x adaptation method (columns);
    'n/a' where the method is not part of the design (meta on DL / PFL)."""
    t = tab[(tab.level == level) & tab.cohort.isin(rs.TG)]
    reps = _reps(t, reps)
    out = pd.DataFrame(index=pd.Index(reps, name="rep"), columns=list(methods), dtype=object)
    for r in reps:
        for m in methods:
            n = t[(t.rep == r) & (t.adaptation_method == m)].cohort.nunique()
            out.loc[r, m] = n if applicable(r, m) else ("n/a" if n == 0 else f"{n} (n/a)")
    return out


def check_zero_shot(tab, level="slide", tol=1e-6):
    """
    The zero-shot C of one (rep, target) must not depend on the adaptation method (same checkpoint, same split).
    Returns one row per (rep, cohort) with n_methods, c_base_min / c_base_max, max_abs_diff, same_zero_shot and the
    runs; rows with same_zero_shot=False point to a different checkpoint / split between the experiment folders.
    """
    t = tab[(tab.level == level) & tab.cohort.isin(rs.TG)]
    g = t.groupby(["rep", "cohort"]).agg(n_methods=("adaptation_method", "nunique"),
                                         methods=("adaptation_method", lambda x: ",".join(sorted(set(x)))),
                                         c_base_min=("c_base", "min"), c_base_max=("c_base", "max"),
                                         runs=("run", lambda x: " | ".join(x))).reset_index()
    g["max_abs_diff"] = g.c_base_max - g.c_base_min
    g["same_zero_shot"] = g.max_abs_diff <= tol
    return g


def available_pairs(tab, pairs, adaptation_method, level="slide", verbose=True, sep=" − "):
    """
    The pairs 'a − b' of `pairs` for which BOTH representations have at least one run with `adaptation_method`
    (at `level`, on a target cohort). results_story.paired_contrasts / delta_table(kind='models') fail when no pair
    of a family has runs (e.g. adaptation_method='meta' and a MeL − PFL pair: PFL is never adapted with 'meta').
    Prints the dropped pairs if verbose. Returns a list (possibly empty).
    """
    t = tab[(tab.level == level) & tab.cohort.isin(rs.TG) & (tab.adaptation_method == adaptation_method)]
    have = set(t.rep.dropna())
    ok = [p for p in pairs if set(p.split(sep)) <= have]
    if verbose and len(ok) < len(pairs):
        miss = [p for p in pairs if p not in ok]
        print(f"[{adaptation_method}] skipped {len(miss)} pair(s) without runs for both models: {miss}")
    return ok


# ----------------------------------------------------------------------------- tables
def method_by_target(tab, level="slide", reps=None, methods=METHODS):
    """Long table: one row per (rep, method, target) with the zero-shot / adapted C, ΔC and ΔIBS and their CIs."""
    cols = ["rep", "modality", "strategy", "adaptation_method", "cohort", "c_base", "c_base_ci_lo", "c_base_ci_hi",
            "c_adapted", "c_adapted_ci_lo", "c_adapted_ci_hi", "c_adapted_ci_pe_lo", "c_adapted_ci_pe_hi",
            "delta", "ci_lo", "ci_hi", "ci_pe_lo", "ci_pe_hi", "p", "ibs_base", "ibs_adapted", "ibs_delta",
            "ibs_ci_lo", "ibs_ci_hi", "ibs_ci_pe_lo", "ibs_ci_pe_hi", "n_episodes_ci_above0", "n_episodes_ci_below0", "run"]
    reps = _reps(tab, reps)
    parts = [_select(tab, level, m, [r for r in reps if applicable(r, m)]) for m in methods]
    out = pd.concat([p for p in parts if len(p)], ignore_index=True)
    out = out[[c for c in cols if c in out]]
    out["_r"] = out.rep.map({r: i for i, r in enumerate(reps)})
    out["_m"] = out.adaptation_method.map({m: i for i, m in enumerate(methods)})
    return out.sort_values(["_r", "_m", "cohort"]).drop(columns=["_r", "_m"]).reset_index(drop=True)


def method_summary(tab, level="slide", reps=None, methods=METHODS, common_targets=True, alpha=0.05):
    """
    Per representation x adaptation method, pooled over targets (equal weights, SE = sqrt(sum SE_t^2) / n, as
    results_story.main_results_table): zero-shot C, adapted C, ΔC = adapted − zero-shot (both intervals), ΔIBS,
    adapted IBS.

    Args:
        common_targets : pool every method of a rep over the targets that ALL its methods have (fair comparison);
                         False -> each method over its own targets.
    Returns:
        DataFrame: rep, modality, strategy, method, n_targets, targets, zs_C/zs_lo/zs_hi, ad_C/ad_lo/ad_hi,
        ad_pe_lo/ad_pe_hi and ibs_ad_pe_lo/ibs_ad_pe_hi (adapted C / IBS, episodes resampled),
        dC/dC_lo/dC_hi/dC_pe_lo/dC_pe_hi/dC_p, dIBS/dIBS_lo/dIBS_hi/dIBS_pe_lo/dIBS_pe_hi/dIBS_p, n_targets_ibs,
        ibs_ad/ibs_ad_lo/ibs_ad_hi, zero_shot_random (DL: the zero-shot is a random init, ΔC is not an adaptation
        gain), best_adapted (highest pooled adapted C among the methods of that rep).
    """
    reps = _reps(tab, reps)
    sel = {m: _select(tab, level, m, [r for r in reps if applicable(r, m)]) for m in methods}
    rows = []
    for r in reps:
        g = {m: sel[m][sel[m].rep == r] for m in methods if applicable(r, m) and len(sel[m])}
        g = {m: d for m, d in g.items() if len(d)}
        if not g:
            continue
        tg = set.intersection(*[set(d.cohort) for d in g.values()]) if common_targets else None
        mod, strat = r.split("_", 1)
        for m, d in g.items():
            if tg is not None:
                d = d[d.cohort.isin(tg)]
            if d.empty:
                continue
            zs, ad = _pool(d, "c_base", "c_base_se", alpha), _pool(d, "c_adapted", "c_adapted_se", alpha)
            dc, dc_pe = _pool(d, "delta", "se", alpha), _pool(d, "delta", "se_pe", alpha)
            di, di_pe = _pool(d, "ibs_delta", "ibs_se", alpha), _pool(d, "ibs_delta", "ibs_se_pe", alpha)
            ia = _pool(d, "ibs_adapted", "ibs_adapted_se", alpha)
            # episodes-resampled intervals of the absolute adapted C / IBS: only when every target has the SE
            # (tables built before c_adapted_se_pe existed -> NaN, never pooled over a smaller set of targets)
            nan4 = (np.nan,) * 4
            ad_pe = _pool(d, "c_adapted", "c_adapted_se_pe", alpha) if rs._has_se(d, "c_adapted_se_pe") else nan4
            di_ok = d.dropna(subset=["ibs_adapted"])
            ia_pe = (_pool(di_ok, "ibs_adapted", "ibs_adapted_se_pe", alpha)
                     if len(di_ok) and rs._has_se(di_ok, "ibs_adapted_se_pe") else nan4)
            rows.append(dict(rep=r, modality=mod, strategy=strat, method=m, n_targets=len(d),
                             targets=",".join(rs.short(c) for c in sorted(d.cohort)),
                             zs_C=zs[0], zs_lo=zs[1], zs_hi=zs[2], ad_C=ad[0], ad_lo=ad[1], ad_hi=ad[2],
                             ad_pe_lo=ad_pe[1], ad_pe_hi=ad_pe[2],
                             dC=dc[0], dC_lo=dc[1], dC_hi=dc[2], dC_pe_lo=dc_pe[1], dC_pe_hi=dc_pe[2], dC_p=dc[3],
                             dIBS=di[0], dIBS_lo=di[1], dIBS_hi=di[2], dIBS_pe_lo=di_pe[1], dIBS_pe_hi=di_pe[2],
                             dIBS_p=di[3], n_targets_ibs=int(d.ibs_delta.notna().sum()),
                             ibs_ad=ia[0], ibs_ad_lo=ia[1], ibs_ad_hi=ia[2], ibs_ad_pe_lo=ia_pe[1], ibs_ad_pe_hi=ia_pe[2],
                             zero_shot_random=strat == "DL"))
    out = pd.DataFrame(rows)
    if len(out):
        out["best_adapted"] = out.ad_C == out.groupby("rep").ad_C.transform("max")
    out.attrs.update(level=level, alpha=alpha, common_targets=common_targets)
    return out


def format_method_summary(ms, digits=3, episodes="fixed", mark_best=True):
    """Display version of method_summary ('estimate [lo, hi]'); ★ = best pooled adapted C of that representation
    (mark_best=False drops it: descriptive only, choosing the method by it is selection on the test set);
    † = zero-shot of a random initialisation (DL: no adaptation gain reported).
    episodes: interval of the adapted C / IBS and of the Δ columns ('fixed' or 'resampled'; the adapted columns fall
    back to 'fixed' for tables built before the episodes-resampled SEs existed)."""
    sfx = {"fixed": "", "resampled": "_pe"}[episodes]
    pick = lambda r, p: ((getattr(r, f"{p}{sfx}_lo", np.nan), getattr(r, f"{p}{sfx}_hi", np.nan))
                         if pd.notna(getattr(r, f"{p}{sfx}_lo", np.nan)) else (getattr(r, f"{p}_lo"), getattr(r, f"{p}_hi")))
    f = lambda v, s=False: "–" if pd.isna(v) else (f"{v + 0.0:+.{digits}f}" if s else f"{v:.{digits}f}")
    ci = lambda m, lo, hi, s=False: f(m, s) + ("" if pd.isna(lo) else f" [{f(lo, s)}, {f(hi, s)}]")
    out = pd.DataFrame({
        "Modality": ms.modality.map(MOD_LABEL), "Strategy": ms.strategy, "Adaptation": ms.method.map(mname),
        "Targets": ms.n_targets,
        "Zero-shot C": [ci(r.zs_C, r.zs_lo, r.zs_hi) + (" †" if r.zero_shot_random else "") for r in ms.itertuples()],
        "Adapted C": [ci(r.ad_C, *pick(r, "ad")) + (" ◊" if sfx and pd.isna(getattr(r, "ad_pe_lo", np.nan)) else "")
                      + (" ★" if mark_best and r.best_adapted else "") for r in ms.itertuples()],
        "ΔC": ["–" if r.zero_shot_random else ci(r.dC, getattr(r, f"dC{sfx}_lo"), getattr(r, f"dC{sfx}_hi"), True)
               for r in ms.itertuples()],
        "ΔIBS": ["–" if r.zero_shot_random else ci(r.dIBS, getattr(r, f"dIBS{sfx}_lo"), getattr(r, f"dIBS{sfx}_hi"), True)
                 for r in ms.itertuples()],
        "Adapted IBS": [ci(r.ibs_ad, *pick(r, "ibs_ad")) for r in ms.itertuples()],
    })
    out.attrs["note"] = (f"Pooled over the targets shared by all methods of a representation, {ms.attrs.get('level', '')} "
                         f"level, 95% CI (adapted C / IBS and Δ: episodes {episodes}). "
                         + ("★ best adapted C of the representation (descriptive). " if mark_best else "")
                         + "† random initialisation: no adaptation gain reported."
                         + (" ◊ adapted C / IBS interval with episodes FIXED (table built before the episodes-resampled SE)."
                            if sfx and ("ad_pe_lo" not in ms or ms.ad_pe_lo.isna().any()) else ""))
    return out


def method_contrasts(tab, pairs=METHOD_PAIRS, reps=None, level="slide", n_boot=500, seed=333, alpha=0.05,
                     load_only=True):
    """
    Paired contrasts between adaptation methods of the SAME checkpoint: Δ = C_adapted(a) − C_adapted(b) (and ΔIBS),
    per target and pooled over targets, both intervals (episodes fixed / resampled). Reuses
    results_story.delta_table(kind='models', contrast='adapted') on a copy of `tab` whose rep is '<rep>@<method>';
    since the zero-shot model is shared, this equals the difference of the adaptation gains.

    Args:
        pairs : (a, b) method pairs, Δ = a − b; a pair is used for a rep only if both methods apply and have runs.
        reps  : representations (default: all present).
        level, n_boot, seed, alpha, load_only : as results_story.delta_table.
    Returns:
        delta_table DataFrame (DELTA_COLS) with comparison '<mod> <strategy>: <a> − <b>' (so plot_delta colours by
        strategy and groups by modality) + rep, method_a, method_b, and the Holm-adjusted pooled p over all pooled
        comparisons of the call (dC_p_holm, dIBS_p_holm; NaN on per-target rows).
    """
    from statsmodels.stats.multitest import multipletests
    t = tab[tab.cohort.isin(rs.TG)].copy()
    t["rep"] = t.rep + "@" + t.adaptation_method
    have = set(t.rep)
    S = " − "
    model_pairs, meta = [], {}
    for r in _reps(tab, reps):
        for a, b in pairs:
            if applicable(r, a) and applicable(r, b) and f"{r}@{a}" in have and f"{r}@{b}" in have:
                p = f"{r}@{a}{S}{r}@{b}"
                model_pairs.append(p)
                meta[p.replace("_", " ")] = dict(comparison=f"{r.replace('_', ' ')}: {mname(a)}{S}{mname(b)}", rep=r, method_a=a, method_b=b)
    if not model_pairs:
        raise ValueError("no representation has runs for both methods of any pair")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dt = rs.delta_table(t, kind="models", pairs=model_pairs, contrast="adapted", level=level, n_boot=n_boot,
                            seed=seed, alpha=alpha, load_only=load_only)
    info = dt.comparison.map(meta).apply(pd.Series)
    dt = dt.drop(columns="comparison").join(info)
    dt = dt[["comparison", "rep", "method_a", "method_b"] + [c for c in dt.columns if c not in info.columns]]
    for pre in ("dC", "dIBS"):
        dt[f"{pre}_p_holm"] = np.nan
        ok = (dt.target == "pooled") & dt[f"{pre}_p"].notna()
        if ok.any():
            dt.loc[ok, f"{pre}_p_holm"] = multipletests(dt.loc[ok, f"{pre}_p"], method="holm")[1]
    dt.attrs.update(kind="models", contrast="adapted, between adaptation methods", level=level)
    return dt


def episode_table(tab, level="slide", reps=None, methods=METHODS, n_boot=500, seed=333):
    """
    Per-episode adapted C (and IBS) of every run, from its bootstrap_replicates_B<n_boot>_seed<seed>.npz
    (point estimates c_adapted (R, E), identical to the trainer's raw_test_metrics at slide level).
    Columns: rep, method, cohort, split, episode, c_base, c_adapted, d_adapted (= c_adapted − c_base), ibs_base,
    ibs_adapted, episode_key (hash of the episode's patient ids, from test_results.pkl: equal across methods when
    the episodes are the same patients), fingerprint (test rows + B + seed).
    """
    import hashlib
    from camel.training.paired_bootstrap import load_replicates, replicates_filename
    rows = []
    for _, r in method_by_target(tab, level, reps, methods).iterrows():
        pf = tab.loc[tab.run == r.run, "pred_path"].iloc[0]
        f = os.path.join(os.path.dirname(pf), replicates_filename(n_boot, seed))
        if not os.path.exists(f):
            warnings.warn(f"no replicate file for {r.run}"); continue
        raw = load_replicates(f)
        L = raw[level]
        tr = os.path.join(os.path.dirname(pf), "test_results.pkl")
        epi = pd.read_pickle(tr).get("episode_patient_ids") if os.path.exists(tr) else None
        ca, cb = np.asarray(L["c_adapted"]), np.asarray(L["c_base"])
        for i in range(ca.shape[0]):
            for e in range(ca.shape[1]):
                key = (hashlib.md5("|".join(sorted(map(str, epi[i][e]))).encode()).hexdigest()[:12]
                       if epi is not None else None)
                rows.append(dict(rep=r.rep, method=r.adaptation_method, cohort=r.cohort, split=i, episode=e,
                                 c_base=cb[i], c_adapted=ca[i, e], d_adapted=ca[i, e] - cb[i],
                                 ibs_base=L["ibs_base"][i, e] if "ibs_base" in L else np.nan,
                                 ibs_adapted=L["ibs_adapted"][i, e] if "ibs_adapted" in L else np.nan,
                                 episode_key=key, fingerprint=L["fingerprint"]))
    return pd.DataFrame(rows)


def _paired_episodes(ep, a, b):
    """Rows of methods a and b on the same (rep, cohort, split, episode); checks that they are the same patients."""
    k = ["rep", "cohort", "split", "episode"]
    m = ep[ep.method == a].merge(ep[ep.method == b], on=k, suffixes=("_a", "_b"))
    if len(m):
        bad = (m.episode_key_a != m.episode_key_b) | (m.fingerprint_a != m.fingerprint_b)
        if bad.any():
            warnings.warn(f"{a} vs {b}: {int(bad.sum())} episode pair(s) with different patients / test rows dropped")
            m = m[~bad]
    return m


def episode_wins(ep, pairs=METHOD_PAIRS):
    """
    Episode-level paired comparison (descriptive): for each rep x target x (a, b), over the n_reps x n_episodes
    paired episodes, the share with C_adapted(a) > C_adapted(b), the mean / median per-episode difference a − b and
    the same for the IBS (share with IBS(a) < IBS(b)). A 'pooled' row per rep pools the episodes of all targets.
    Inference is in method_contrasts (episodes share the test set, so they are not independent observations).
    """
    rows = []
    for a, b in pairs:
        m = _paired_episodes(ep, a, b)
        if m.empty:
            continue
        m = m.assign(d=m.c_adapted_a - m.c_adapted_b, di=m.ibs_adapted_a - m.ibs_adapted_b)
        for (rep, coh), g in list(m.groupby(["rep", "cohort"])) + [((rep, "pooled"), g) for rep, g in m.groupby("rep")]:
            rows.append(dict(rep=rep, target=rs.short(coh) if coh != "pooled" else coh, a=a, b=b, n_episodes=len(g),
                             frac_a_better=(g.d > 0).mean(), frac_tie=(g.d == 0).mean(), mean_dC=g.d.mean(),
                             median_dC=g.d.median(), q25_dC=g.d.quantile(0.25), q75_dC=g.d.quantile(0.75),
                             frac_a_better_ibs=(g.di < 0).mean() if g.di.notna().any() else np.nan,
                             mean_dIBS=g.di.mean()))
    out = pd.DataFrame(rows)
    if len(out):
        order = {r: i for i, r in enumerate(REP_ORDER)}
        out = out.assign(_r=out.rep.map(order), _p=out.target.eq("pooled")).sort_values(["a", "b", "_r", "_p", "target"])
        out = out.drop(columns=["_r", "_p"]).reset_index(drop=True)
    return out


# ----------------------------------------------------------------------------- appendix-figure helpers
def _fmt_tick(dec):
    """Tick formatter with `dec` decimals, a true minus sign and a bare '0'."""
    return FuncFormatter(lambda v, _: "0" if abs(v) < 1e-12 else f"{v:.{dec}f}".replace("-", "\u2212"))


def _dense_yticks(ax, fsize, min_gap=1.4, minor=True):
    """
    Linear y axis: the SMALLEST 'nice' major step whose tick spacing on screen is at least min_gap x the tick-label
    font size (as many labelled ticks as fit without crowding), minor ticks halfway, labels with just enough decimals.
    Call after the limits and the layout are final (uses the rendered axis height).
    """
    lo, hi = ax.get_ylim()
    h_pt = ax.get_position().height * ax.figure.get_figheight() * 72
    rng = abs(hi - lo) or 1.0
    steps = [m * 10.0 ** e for e in range(-3, 4) for m in (1, 2, 2.5, 5)]
    step = next((s for s in steps if s / rng * h_pt >= min_gap * fsize), steps[-1])
    ax.yaxis.set_major_locator(mpl.ticker.MultipleLocator(step))
    ax.yaxis.set_minor_locator(mpl.ticker.AutoMinorLocator(2) if minor else mpl.ticker.NullLocator())
    s = f"{step:.6f}".rstrip("0").rstrip(".")
    ax.yaxis.set_major_formatter(_fmt_tick(len(s.split(".")[1]) if "." in s else 0))
    return step


def _log_yticks(ax, fsize, min_gap=1.5,
                prio=(1, 2, 0.5, 4, 0.25, 8, 0.125, 16, 1.5, 3, 0.75, 6, 0.33, 12)):
    """Log y axis: 'nice' values in priority order (1, 2, 0.5, 4, ... then 1.5, 3, 0.75 ...), each kept only if it
    is at least min_gap x the font size away from every kept tick on screen."""
    lo, hi = ax.get_ylim()
    h_pt = ax.get_position().height * ax.figure.get_figheight() * 72
    min_dec = min_gap * fsize / h_pt * np.log10(hi / lo)
    keep = []
    for v in prio:
        if lo <= v <= hi and all(abs(np.log10(v / k)) >= min_dec for k in keep):
            keep.append(v)
    ax.yaxis.set_major_locator(mpl.ticker.FixedLocator(sorted(keep)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())


def _fig_header(fig, title, subtitle, f_title, f_sub, top_in=0.12):
    """Bold title + normal-weight subtitle, left-aligned at the top of the figure (positions in inches)."""
    H = fig.get_figheight()
    fig.text(0.006, 1 - top_in / H, title, ha="left", va="top", fontsize=f_title, fontweight="bold")
    if subtitle:
        fig.text(0.006, 1 - (top_in + 1.45 * f_title / 72) / H, subtitle, ha="left", va="top", fontsize=f_sub,
                 color="0.25")


def _km_title_parts(km, what):
    """(bold title, detail subtitle) for the KM method figures, e.g. ('WSI+RNA · PFL: survival gap ...', 'test ...')."""
    mod, st = km["rep"].split("_", 1)
    thr = km["threshold"].replace("_", " ") if isinstance(km["threshold"], str) else f"cut-off {km['threshold']}"
    sp = "all splits" if km["split"] == "all" else f"split {km['split']}"
    qs = "" if km["q"] == 0.5 else f", q = {km['q']}"
    un = "" if km.get("unit", "patient") == "patient" else "; slide rows"
    return (f"{MOD_LABEL.get(mod, mod)} · {st}: {what}",
            f"High vs low predicted risk, {thr} cut-off{qs}; {sp}{un}")


# ----------------------------------------------------------------------------- figures
def _x_layout(reps, gap=0.6):
    """x position of each rep, with a gap between modalities; returns (x dict, group spans)."""
    x, pos, prev, spans = {}, 0.0, None, []
    for r in reps:
        mod = r.split("_")[0]
        if prev is not None and mod != prev:
            pos += gap
        if prev != mod:
            spans.append([mod, pos, pos])
        x[r] = pos; spans[-1][2] = pos; pos += 1; prev = mod
    return x, spans


def _legend_methods(methods, zero_shot=True, extra=()):
    hs = ([mpl.lines.Line2D([], [], marker="o", ls="", mfc="white", mec="0.35", ms=6, label="zero-shot")] if zero_shot else [])
    hs += [mpl.lines.Line2D([], [], marker=MMK[m], ls="", color=MCOL[m], mec="k", mew=0.4, ms=6, label=mname(m)) for m in methods]
    return hs + list(extra)

def plot_methods_pooled2(ms, reps=None, methods=None, episodes="resampled", show_ibs=True, title=None,
                        sig="resampled", width=7.2, panel_h=1.85, labels=None, fs=(10, 9, 8)):
    """
    Manuscript version of the pooled adaptation-method overview (one column group per representation).
      A  C-index: zero-shot (open grey) and adapted C of each method (filled), 95 % CI;
      B  ΔC = adapted − zero-shot per method (thick bar = CI episodes fixed, thin = episodes resampled;
         filled marker = the CI chosen by `sig` excludes 0); DL marked n/a (random-init zero-shot);
      C  ΔIBS (< 0 = better), same encoding.
    width   : figure width in inches (7.2 in ≈ 183 mm, double-column). Fonts are set for print at this width.
    panel_h : height of each panel in inches.
    labels  : optional {method: legend label}, e.g. {"head": "Head fine-tuning"}.
    fs      : (labels/headers, ticks/legend, annotations) font sizes in pt.
    title   : None -> no suptitle (put it in the caption); pass a string to add one.
    Uses the module globals METHODS, REP_ORDER, MOD_LABEL, MMK, MCOL as before.
    """
    if episodes not in ("both", "fixed", "resampled") or sig not in ("fixed", "resampled"):
        raise ValueError("episodes must be 'both' | 'fixed' | 'resampled'; sig 'fixed' | 'resampled'")
    if episodes != "both":
        sig = episodes
    sfx_sig = "_pe" if sig == "resampled" else ""
    f_lab, f_tick, f_ann = fs
    labels = labels or {}
    methods = methods if methods is not None else METHODS
    reps = [r for r in (reps or REP_ORDER) if r in set(ms.rep)]
    methods = [m for m in methods if m in set(ms.method)]

    # --- x layout: representations grouped by modality, gap between modality groups
    x, spans, pos, cur = {}, [], 0.0, None
    for r in reps:
        mod = r.split("_", 1)[0]
        if cur is not None and mod != cur:
            pos += 0.5
        if mod != cur:
            spans.append([mod, pos, pos])
            cur = mod
        x[r] = pos
        spans[-1][2] = pos
        pos += 1.0
    nm = len(methods)
    w = 0.84 / (nm + 1)
    off = {"zero-shot": -0.42 + 0.5 * w, **{m: -0.42 + (i + 1.5) * w for i, m in enumerate(methods)}}

    panels = [("C", "C-index"), ("dC", "ΔC-index\n(adapted − zero-shot)")]
    if show_ibs and ms.dIBS.notna().any():
        panels.append(("dIBS", "ΔIBS\n(adapted − zero-shot)"))
    cue = {"dC": "> 0: adaptation improves", "dIBS": "< 0: adaptation improves"}

    with mpl.rc_context({"font.size": f_tick, "axes.linewidth": 0.8, "xtick.major.width": 0.8,
                         "ytick.major.width": 0.8, "xtick.labelsize": f_tick, "ytick.labelsize": f_tick,
                         "axes.spines.top": False, "axes.spines.right": False}):
        fig, axes = plt.subplots(len(panels), 1, figsize=(width, panel_h * len(panels) + 1.0),
                                 sharex=True, squeeze=False)
        axes = axes[:, 0]
        d = ms.set_index(["rep", "method"])
        MS, LW_CI, LW_FIX = 6.5, 1.3, 3.2
        for ax, (key, lab) in zip(axes, panels):
            if key == "C":
                ax.axhline(0.5, color="0.55", lw=0.8, ls=":", zorder=0)
            else:
                ax.axhline(0, color="0.35", lw=0.9, zorder=0)
            for r in reps:
                if key == "C":
                    zr = ms[ms.rep == r].iloc[0]
                    xz = x[r] + off["zero-shot"]
                    ax.errorbar(xz, zr.zs_C, yerr=[[zr.zs_C - zr.zs_lo], [zr.zs_hi - zr.zs_C]], fmt="o",
                                mfc="white", mec="0.35", mew=1.1, ecolor="0.55", ms=MS, lw=LW_CI, zorder=3)
                    if zr.zero_shot_random:
                        ax.annotate("†", (xz, zr.zs_hi), xytext=(0, 1), textcoords="offset points",
                                    ha="center", va="bottom", fontsize=f_ann + 1, color="0.35")
                elif ms[ms.rep == r].zero_shot_random.all():
                    ax.text(x[r], 0, "n/a", transform=ax.transData,
                            ha="center", va="center", fontsize=f_ann, color="0.5", style="italic",
                            bbox=dict(fc="white", ec="none", pad=1.0), zorder=1)
                for m in methods:
                    if (r, m) not in d.index:
                        continue
                    q = d.loc[(r, m)]
                    xx = x[r] + off[m]
                    if key == "C":
                        lo_k, hi_k = f"ad{sfx_sig}_lo", f"ad{sfx_sig}_hi"
                        a_lo, a_hi = ((q[lo_k], q[hi_k]) if lo_k in q.index and pd.notna(q[lo_k])
                                      else (q.ad_lo, q.ad_hi))
                        ax.errorbar(xx, q.ad_C, yerr=[[q.ad_C - a_lo], [a_hi - q.ad_C]], fmt=MMK[m],
                                    color=MCOL[m], mec="k", mew=0.5, ms=MS, lw=LW_CI, zorder=3)
                        continue
                    if q.zero_shot_random or pd.isna(q[key]):
                        continue
                    if episodes in ("both", "resampled") and pd.notna(q[f"{key}_pe_lo"]):
                        ax.plot([xx, xx], [q[f"{key}_pe_lo"], q[f"{key}_pe_hi"]], color=MCOL[m], lw=LW_CI, zorder=2)
                    if episodes in ("both", "fixed"):
                        ax.plot([xx, xx], [q[f"{key}_lo"], q[f"{key}_hi"]], color=MCOL[m], lw=LW_FIX,
                                zorder=2, solid_capstyle="butt")
                    lo, hi = q[f"{key}{sfx_sig}_lo"], q[f"{key}{sfx_sig}_hi"]
                    excl = lo > 0 or hi < 0
                    ax.plot(xx, q[key], MMK[m], ms=MS, mfc=MCOL[m] if excl else "white",
                            mec="k" if excl else MCOL[m], mew=0.5 if excl else 1.3, zorder=4)
            ax.set_ylabel(lab, fontsize=f_lab, linespacing=1.15)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "0" if abs(v) < 1e-12 else f"{v:.2f}".replace("-", "\u2212")))
            ax.grid(axis="y", color="0.92", lw=0.6, zorder=0)
            ax.margins(y=0.08)
            for _, s0, _s1 in spans[1:]:
                ax.axvline(s0 - 0.75, color="0.82", lw=0.8, zorder=0)
            if key in cue:
                ax.text(0.995, 0.97, cue[key], transform=ax.transAxes, ha="right", va="top",
                        fontsize=f_ann, color="0.35", style="italic")
        axes[-1].set_xticks([x[r] for r in reps])
        axes[-1].set_xticklabels([r.split("_", 1)[1] for r in reps], fontsize=f_tick)
        axes[-1].tick_params(axis="x", length=0, pad=4)
        axes[-1].set_xlim(-0.55, max(x.values()) + 0.55)
        for a in axes[:-1]:
            a.tick_params(axis="x", length=0)
        # modality headers above panel A
        for mod, s0, s1 in spans:
            axes[0].text((s0 + s1) / 2, 1.03, MOD_LABEL.get(mod, mod), transform=axes[0].get_xaxis_transform(),
                         ha="center", va="bottom", fontsize=f_lab, fontweight="bold")
        for a, letter in zip(axes, "ABC"):
            a.text(-0.13, 1.02, letter, transform=a.transAxes, ha="left", va="bottom",
                   fontsize=f_lab + 2, fontweight="bold")

        # legend: series first, then encodings
        hs = [mpl.lines.Line2D([], [], marker="o", ls="", ms=MS, mfc="white", mec="0.35", mew=1.1,
                               label=labels.get("zero-shot", "zero-shot"))]
        hs += [mpl.lines.Line2D([], [], marker=MMK[m], ls="", ms=MS, mfc=MCOL[m], mec="k", mew=0.5,
                                label=labels.get(m, mname(m))) for m in methods]
        if episodes in ("both", "fixed"):
            hs.append(mpl.lines.Line2D([], [], color="0.4", lw=LW_FIX, label="95% CI, episodes fixed"))
        if episodes in ("both", "resampled"):
            hs.append(mpl.lines.Line2D([], [], color="0.4", lw=LW_CI, label="95% CI, episodes resampled"))
        hs.append(mpl.lines.Line2D([], [], marker="o", ls="", ms=MS, mfc="white", mec="0.35", mew=1.1,
                                   label="open marker: Δ 95% CI includes 0"))
        top = 1 - (0.70 if title else 0.50) / fig.get_figheight()
        fig.legend(handles=hs, loc="lower center", ncol=len(hs) if len(hs) <= 4 else (len(hs) + 1) // 2,
                   frameon=False, fontsize=f_tick, handletextpad=0.3, columnspacing=1.4,
                   bbox_to_anchor=(0.5, top + 0.005), borderaxespad=0)
        if title:
            fig.suptitle(title, x=0.01, ha="left", fontsize=f_lab)
        fig.align_ylabels(axes)
        fig.subplots_adjust(left=0.14, right=0.99, bottom=0.05,
                            top=top - 0.40 / fig.get_figheight(), hspace=0.18)
    return fig


def plot_methods_pooled(ms, reps=None, methods=METHODS, episodes="resampled", show_ibs=True, title=None, sig="resampled"):
    """
    Pooled overview of every adaptation method, one column group per representation (grouped by modality):
      A  C-index: zero-shot (open grey) and adapted C of each method (filled), 95 % CI (adapted C: the interval
         chosen by `sig`, episodes resampled by default);
      B  ΔC = adapted − zero-shot per method: thick bar = CI episodes fixed, thin = episodes resampled;
         filled marker = the CI chosen by `sig` excludes 0 ('resampled' by default, the interval of the tables;
         with episodes='fixed' / 'resampled' only that bar is drawn and the fill follows it) (DL omitted: random-init zero-shot);
      C  ΔIBS (< 0 = better), same encoding (show_ibs=True).
    ms : output of method_summary.
    """
    if episodes not in ("both", "fixed", "resampled") or sig not in ("fixed", "resampled"):
        raise ValueError("episodes must be 'both' | 'fixed' | 'resampled'; sig 'fixed' | 'resampled'")
    if episodes != "both":
        sig = episodes
    sfx_sig = "_pe" if sig == "resampled" else ""
    reps = [r for r in (reps or REP_ORDER) if r in set(ms.rep)]
    methods = [m for m in methods if m in set(ms.method)]
    x, spans = _x_layout(reps)
    nm = len(methods)
    w = 0.8 / (nm + 1)
    off = {"zero-shot": -0.4 + 0.5 * w, **{m: -0.4 + (i + 1.5) * w for i, m in enumerate(methods)}}
    panels = [("C", "C-index (pooled over targets)"), ("dC", "ΔC-index (adapted − zero-shot)")]
    if show_ibs and ms.dIBS.notna().any():
        panels.append(("dIBS", "ΔIBS (adapted − zero-shot)"))
    fig, axes = plt.subplots(len(panels), 1, figsize=(max(7.5, 0.62 * len(reps) * (nm + 1) / 2 + 2), 2.5 * len(panels) + 0.8),
                             sharex=True, squeeze=False)
    axes = axes[:, 0]
    d = ms.set_index(["rep", "method"])
    for ax, (key, lab) in zip(axes, panels):
        if key != "C":
            ax.axhline(0, color="0.35", lw=0.8, zorder=0)
        for r in reps:
            if key == "C":
                zr = ms[ms.rep == r].iloc[0]
                ax.errorbar(x[r] + off["zero-shot"], zr.zs_C, yerr=[[zr.zs_C - zr.zs_lo], [zr.zs_hi - zr.zs_C]],
                            fmt="o", mfc="white", mec="0.35", ecolor="0.55", ms=5, lw=1, zorder=3)
                if zr.zero_shot_random:
                    ax.annotate("†", (x[r] + off["zero-shot"], zr.zs_hi), xytext=(0, 2), textcoords="offset points",
                                ha="center", fontsize=8, color="0.35")
            for m in methods:
                if (r, m) not in d.index:
                    continue
                q = d.loc[(r, m)]
                xx = x[r] + off[m]
                if key == "C":
                    a_lo, a_hi = ((q.get(f"ad{sfx_sig}_lo", np.nan), q.get(f"ad{sfx_sig}_hi", np.nan))
                                  if pd.notna(q.get(f"ad{sfx_sig}_lo", np.nan)) else (q.ad_lo, q.ad_hi))
                    ax.errorbar(xx, q.ad_C, yerr=[[q.ad_C - a_lo], [a_hi - q.ad_C]], fmt=MMK[m], color=MCOL[m],
                                mec="k", mew=0.4, ms=6, lw=1.2, zorder=3)
                    continue
                if q.zero_shot_random or pd.isna(q[key]):
                    continue
                if episodes in ("both", "resampled") and pd.notna(q[f"{key}_pe_lo"]):
                    ax.plot([xx, xx], [q[f"{key}_pe_lo"], q[f"{key}_pe_hi"]], color=MCOL[m], lw=1.0, zorder=2)
                if episodes in ("both", "fixed"):
                    ax.plot([xx, xx], [q[f"{key}_lo"], q[f"{key}_hi"]], color=MCOL[m], lw=3.0, zorder=2, solid_capstyle="butt")
                lo, hi = q[f"{key}{sfx_sig}_lo"], q[f"{key}{sfx_sig}_hi"]
                excl = lo > 0 or hi < 0
                ax.plot(xx, q[key], MMK[m], ms=6, mfc=MCOL[m] if excl else "white", mec=MCOL[m] if not excl else "k",
                        mew=1.0 if not excl else 0.5, zorder=4)
        if key == "C":
            ax.axhline(0.5, color="0.5", lw=0.7, ls=":", zorder=0)
        ax.set_ylabel(lab, fontsize=9)
        ax.grid(axis="y", color="0.93", lw=0.6, zorder=0)
        for _, s0, s1 in spans[1:]:
            ax.axvline(s0 - 0.8, color="0.85", lw=0.8, zorder=0)
    axes[-1].set_xticks([x[r] for r in reps])
    axes[-1].set_xticklabels([r.split("_", 1)[1] for r in reps], fontsize=9)
    for mod, s0, s1 in spans:
        axes[-1].annotate(MOD_LABEL.get(mod, mod), xy=((s0 + s1) / 2, 0), xycoords=("data", "axes fraction"),
                          xytext=(0, -26), textcoords="offset points", ha="center", va="top", fontsize=9, fontweight="bold")
    axes[-1].set_xlim(-0.6, max(x.values()) + 0.6)
    for a, letter in zip(axes, "ABC"):
        a.set_title(letter, loc="left", fontweight="bold", fontsize=10)
    extra = []
    if episodes in ("both", "fixed"):          # legend lists only the bars actually drawn
        extra.append(mpl.lines.Line2D([], [], color="0.4", lw=3, label="95% CI, episodes fixed"))
    if episodes in ("both", "resampled"):
        extra.append(mpl.lines.Line2D([], [], color="0.4", lw=1, label="95% CI, episodes resampled"))
    which = "episodes resampled" if sig == "resampled" else "episodes fixed"
    extra.append(mpl.lines.Line2D([], [], marker="o", ls="", mfc="white", mec="0.3", label=f"open: Δ CI ({which}) includes 0"))
    fig.legend(handles=_legend_methods(methods, extra=extra), loc="lower center", ncol=7, frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, -0.06))
    fig.suptitle(title or f"Adaptation methods, {ms.attrs.get('level', '')} level, pooled over targets "
                          f"({'common targets per representation' if ms.attrs.get('common_targets', True) else 'own targets'})",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    return fig


def _label_rows(axes, ylabel):
    """y label + tick labels on the first VISIBLE panel of every row (sharey hides them on inner columns)."""
    for row in axes:
        vis = [a for a in row if a.get_visible()]
        if vis:
            vis[0].set_ylabel(ylabel, fontsize=9)
            vis[0].yaxis.set_tick_params(labelleft=True)


def _rep_grid(reps):
    mods = list(dict.fromkeys(r.split("_", 1)[0] for r in reps))
    strats = [s for s in ("DL", "PFL", "MeL", "PFL+MeL") if any(r.split("_", 1)[1] == s for r in reps)]
    return mods, strats


def plot_method_slopes(mt, ms=None, reps=None, methods=METHODS, ylim=None):
    """
    Per representation (rows = modality, columns = strategy): x = zero-shot, then each adaptation method; one thin line
    per target (target colour) connecting its zero-shot C to the adapted C of every method, and the pooled values
    (black, from ms = method_summary if given). A line that goes up from 'zero-shot' means adaptation helps on that
    target; the slope between two methods is their difference on that target.
    mt : output of method_by_target.
    """
    reps = [r for r in (reps or REP_ORDER) if r in set(mt.rep)]
    mods, strats = _rep_grid(reps)
    fig, axes = plt.subplots(len(mods), len(strats), figsize=(2.7 * len(strats) + 0.6, 2.35 * len(mods) + 0.9),
                             sharey=True, squeeze=False)
    for ax in axes.ravel():
        ax.set_visible(False)
    for r in reps:
        mod, st = r.split("_", 1)
        ax = axes[mods.index(mod), strats.index(st)]
        ax.set_visible(True)
        ms_r = [m for m in methods if applicable(r, m) and ((mt.rep == r) & (mt.adaptation_method == m)).any()]
        xs = ["zero-shot"] + ms_r
        d = mt[mt.rep == r]
        for c in rs.TG:
            g = d[d.cohort == c].set_index("adaptation_method")
            if g.empty:
                continue
            y = [g.c_base.iloc[0]] + [g.loc[m, "c_adapted"] if m in g.index else np.nan for m in ms_r]
            ax.plot(range(len(xs)), y, "-", color=rs.TCOL[c], lw=1.1, alpha=0.85, zorder=2)
            ax.plot(0, y[0], "o", mfc="white", mec=rs.TCOL[c], ms=4, zorder=3)
            for j, m in enumerate(ms_r, 1):
                if pd.notna(y[j]):
                    ax.plot(j, y[j], MMK[m], color=rs.TCOL[c], ms=4, zorder=3)
        if ms is not None and (ms.rep == r).any():
            p = ms[ms.rep == r].set_index("method")
            y = [p.zs_C.iloc[0]] + [p.loc[m, "ad_C"] if m in p.index else np.nan for m in ms_r]
            ax.plot(range(len(xs)), y, "-", color="k", lw=2.2, zorder=4)
            for j, m in enumerate(["zero-shot"] + ms_r):
                ax.plot(j, y[j], MMK.get(m, "o"), ms=6.5, mfc="white" if j == 0 else MCOL[m], mec="k", mew=0.8, zorder=5)
        ax.axhline(0.5, color="0.5", lw=0.7, ls=":", zorder=0)
        ax.set_xticks(range(len(xs)))
        ax.set_xticklabels(["zero\nshot" + (" †" if st == "DL" else "")] + [mname(m) for m in ms_r], fontsize=10)
        ax.set_xlim(-0.35, len(xs) - 0.65)
        ax.set_title(f"{MOD_LABEL.get(mod, mod)} · {st}", fontsize=12, loc="left")
        ax.grid(axis="y", color="0.93", lw=0.6, zorder=0)
    _label_rows(axes, "C-index")
    if ylim:
        axes[0, 0].set_ylim(*ylim)
    hs = [mpl.lines.Line2D([], [], color=rs.TCOL[c], lw=1.2, label=rs.short(c)) for c in rs.TG]
    hs += [mpl.lines.Line2D([], [], color="k", lw=2.2, label="pooled")] if ms is not None else []
    hs += [mpl.lines.Line2D([], [], marker=MMK[m], ls="", color="0.3", label=mname(m)) for m in methods]
    fig.legend(handles=hs, loc="lower center", ncol=len(hs), frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Zero-shot → adapted C per adaptation method (one line per target; † DL zero-shot = random init)",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    return fig


def plot_methods_by_target(mt, ms=None, reps=None, methods=METHODS, adapted_ci="patients+episodes", panel_w=3.75,
                           panel_h=1.75, fs=(14, 12, 11), title=None, ylim=None):
    """
    Per representation (rows = modality, columns = strategy): x = target (+ 'pooled' if ms is given), zero-shot C
    (grey open circle) and adapted C of each method (dodged, method colour / marker) with 95 % bootstrap CI
    ('patients' = episodes fixed, 'patients+episodes' = resampled). † = DL zero-shot is a random initialisation.

    Layout is set in inches: panel_w x panel_h per panel; fs = (title / panel titles, ticks / legend, notes) in pt.
    y ticks: the densest 'nice' step that does not crowd the labels (_dense_yticks), shared by all panels.
    """
    f_lab, f_tick, f_ann = fs
    reps = [r for r in (reps or REP_ORDER) if r in set(mt.rep)]
    mods, strats = _rep_grid(reps)
    lo_c, hi_c = (("c_adapted_ci_lo", "c_adapted_ci_hi") if adapted_ci == "patients"
                  else ("c_adapted_ci_pe_lo", "c_adapted_ci_pe_hi"))
    cols = [rs.short(t) for t in rs.TG] + (["pooled"] if ms is not None else [])
    nr, nc = len(mods), len(strats)
    L, R, T, B, HG, WG = 0.95, 0.12, 0.92, 0.80, 0.62, 0.22          # margins / gaps (inches)
    W, H = L + nc * panel_w + (nc - 1) * WG + R, T + nr * panel_h + (nr - 1) * HG + B
    with mpl.rc_context({"font.size": f_tick, "xtick.labelsize": f_tick, "ytick.labelsize": f_tick,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.9}):
        fig, axes = plt.subplots(nr, nc, figsize=(W, H), sharey=True, squeeze=False)
        fig.subplots_adjust(left=L / W, right=1 - R / W, top=1 - T / H, bottom=B / H,
                            hspace=HG / panel_h, wspace=WG / panel_w)
        for ax in axes.ravel():
            ax.set_visible(False)
        for r in reps:
            mod, st = r.split("_", 1)
            ax = axes[mods.index(mod), strats.index(st)]
            ax.set_visible(True)
            ms_r = [m for m in methods if applicable(r, m)]
            w = 0.82 / (len(ms_r) + 1)
            for i, c in enumerate(cols):
                if c == "pooled":
                    p = ms[ms.rep == r].set_index("method")
                    if p.empty:
                        continue
                    vals = {"zero-shot": (p.zs_C.iloc[0], p.zs_lo.iloc[0], p.zs_hi.iloc[0])}
                    pe = adapted_ci != "patients" and "ad_pe_lo" in p and p.ad_pe_lo.notna().all()
                    lo_p, hi_p = ("ad_pe_lo", "ad_pe_hi") if pe else ("ad_lo", "ad_hi")
                    vals.update({m: (p.loc[m, "ad_C"], p.loc[m, lo_p], p.loc[m, hi_p]) for m in ms_r if m in p.index})
                else:
                    g = mt[(mt.rep == r) & (mt.cohort == f"TCGA-{c}")].set_index("adaptation_method")
                    if g.empty:
                        continue
                    vals = {"zero-shot": (g.c_base.iloc[0], g.c_base_ci_lo.iloc[0], g.c_base_ci_hi.iloc[0])}
                    vals.update({m: (g.loc[m, "c_adapted"], g.loc[m, lo_c], g.loc[m, hi_c]) for m in ms_r if m in g.index})
                for j, k in enumerate(["zero-shot"] + ms_r):
                    if k not in vals:
                        continue
                    v, lo, hi = vals[k]
                    xx = i - 0.41 + (j + 0.5) * w
                    if k == "zero-shot":
                        ax.errorbar(xx, v, yerr=[[v - lo], [hi - v]], fmt="o", mfc="white", mec="0.3", mew=1.3,
                                    ecolor="0.55", ms=6.5, lw=1.3, zorder=3)
                    else:
                        ax.errorbar(xx, v, yerr=[[v - lo], [hi - v]], fmt=MMK[k], color=MCOL[k], mec="k", mew=0.6,
                                    ms=7 if MMK[k] != "s" else 6.3, lw=1.3, zorder=4)
            if ms is not None:
                ax.axvspan(len(cols) - 1.5, len(cols) - 0.5, color="0.94", lw=0, zorder=0)
            ax.axhline(0.5, color="0.45", lw=0.9, ls=":", zorder=1)
            ax.set_xticks(range(len(cols)))
            ax.set_xticklabels(cols, fontsize=f_tick)
            if ms is not None:
                ax.get_xticklabels()[-1].set_fontweight("bold")
            ax.tick_params(axis="x", length=0, pad=4)
            ax.set_xlim(-0.5, len(cols) - 0.5)
            ax.set_title(f"{MOD_LABEL.get(mod, mod)} · {st}" + (" †" if st == "DL" else ""), fontsize=f_lab - 1,
                         fontweight="bold", loc="left", pad=5)
            ax.grid(axis="y", which="major", color="0.88", lw=0.7, zorder=0)
            ax.tick_params(axis="y", which="minor", length=2.5)
        _label_rows(axes, "C-index")
        for row in axes:
            for a in row:
                a.yaxis.label.set_fontsize(f_tick + 1)
        if ylim:
            axes[0, 0].set_ylim(*ylim)
        _dense_yticks(next(a for a in axes.ravel() if a.get_visible()), f_tick)
        hs = _legend_methods(methods)
        for h in hs:
            h.set_markersize(8)
        fig.legend(handles=hs, loc="lower center", ncol=len(hs), frameon=False, fontsize=f_tick,
                   bbox_to_anchor=(0.5, 0.04 / H), borderaxespad=0, handletextpad=0.35, columnspacing=2.2)
        ci_txt = "episodes fixed" if adapted_ci == "patients" else "episodes resampled"
        _fig_header(fig, title or "Zero-shot and adapted C-index per target and adaptation method",
                    f"95% bootstrap CI ({ci_txt}); grey column = pooled over targets; "
                    f"† DL zero-shot = random initialisation; dotted line = C 0.5", f_lab + 1, f_ann)
    return fig


def plot_method_contrast_heatmap(dt, metric="dC", episodes="fixed", lim=None):
    """
    Heatmap of the method contrasts (method_contrasts): rows = '<rep>: a − b', columns = targets + pooled; colour = Δ
    (ΔC: red = a better; ΔIBS: colours flipped so red = a better too), bold + '*' = 95 % CI excludes 0
    (episodes 'fixed' or 'resampled').
    """
    sfx = "" if episodes == "fixed" else "_pe"
    comps = list(dict.fromkeys(dt.comparison))
    cols = [rs.short(t) for t in rs.TG if rs.short(t) in set(dt.target)] + ["pooled"]
    V = dt.pivot(index="comparison", columns="target", values=metric).reindex(index=comps, columns=cols)
    LO = dt.pivot(index="comparison", columns="target", values=f"{metric}{sfx}_lo").reindex(index=comps, columns=cols)
    HI = dt.pivot(index="comparison", columns="target", values=f"{metric}{sfx}_hi").reindex(index=comps, columns=cols)
    sig = (LO > 0) | (HI < 0)
    sign = 1 if metric == "dC" else -1
    lim = lim or max(1e-3, np.nanmax(np.abs(V.values)))
    fig, ax = plt.subplots(figsize=(0.95 * len(cols) + 3.2, 0.36 * len(comps) + 1.4))
    im = ax.imshow(sign * V.values.astype(float), cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    for (i, j), v in np.ndenumerate(V.values.astype(float)):
        if np.isnan(v):
            ax.text(j, i, "–", ha="center", va="center", fontsize=7, color="0.6"); continue
        s = bool(sig.values[i, j])
        ax.text(j, i, f"{v:+.3f}" + ("*" if s else ""), ha="center", va="center", fontsize=7,
                fontweight="bold" if s else "normal", color="w" if abs(v) > 0.6 * lim else "k")
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, fontsize=8)
    ax.set_yticks(range(len(comps))); ax.set_yticklabels(comps, fontsize=8)
    ax.axvline(len(cols) - 1.5, color="k", lw=0.8)
    prev = None
    for i, c in enumerate(comps):
        mod = c.split()[0]
        if prev is not None and mod != prev:
            ax.axhline(i - 0.5, color="0.3", lw=0.6)
        prev = mod
    name = {"dC": "ΔC-index (a − b)", "dIBS": "ΔIBS (a − b)"}[metric]
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02).set_label(name + ("" if metric == "dC" else ", sign flipped: red = a better"), fontsize=8)
    ax.set_title(f"{name} between adaptation methods; * bold = 95% CI excludes 0 (episodes {episodes}); red = a better",
                 loc="left", fontsize=9)
    fig.tight_layout()
    return fig


def plot_episode_pairs(ep, a="full", b="head", reps=None, metric="c"):
    """
    Paired episode scatter: for every (target, split, episode) the adapted C (metric='c') or IBS ('ibs') of method
    a (y) against method b (x) on the SAME 20-patient episode and test split; identity line; large outlined marker
    = target mean. Panel text: share of episodes where a is better and the median difference.
    ep : output of episode_table.
    """
    m = _paired_episodes(ep, a, b)
    na, nb = mname(a), mname(b)                     # display names ('meta' -> 'K-step')
    if m.empty:
        raise ValueError(f"no representation has both '{a}' and '{b}' runs")
    col = "c_adapted" if metric == "c" else "ibs_adapted"
    reps = [r for r in (reps or REP_ORDER) if r in set(m.rep)]
    mods, strats = _rep_grid(reps)
    one_row = len(strats) == 1                      # e.g. meta: only the MeL checkpoints -> one row of modalities
    nr, nc = (1, len(mods)) if one_row else (len(mods), len(strats))
    fig, axes = plt.subplots(nr, nc, figsize=(2.7 * nc + 0.6, 2.7 * nr + 0.8), squeeze=False)
    for ax in axes.ravel():
        ax.set_visible(False)
    for r in reps:
        mod, st = r.split("_", 1)
        ax = axes[0, mods.index(mod)] if one_row else axes[mods.index(mod), strats.index(st)]
        ax.set_visible(True)
        g = m[m.rep == r]
        xa, ya = g[f"{col}_b"], g[f"{col}_a"]
        lo, hi = np.nanmin([xa.min(), ya.min()]), np.nanmax([xa.max(), ya.max()])
        pad = 0.04 * (hi - lo + 1e-9)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color="0.5", lw=0.8, ls="--", zorder=1)
        for c in rs.TG:
            gc = g[g.cohort == c]
            if gc.empty:
                continue
            ax.scatter(gc[f"{col}_b"], gc[f"{col}_a"], s=9, color=rs.TCOL[c], alpha=0.55, lw=0, zorder=2)
            ax.plot(gc[f"{col}_b"].mean(), gc[f"{col}_a"].mean(), "o", ms=7, color=rs.TCOL[c], mec="k", mew=0.9, zorder=3)
        d = ya - xa
        better = (d > 0).mean() if metric == "c" else (d < 0).mean()
        ax.text(0.03, 0.97, f"{na} better: {100 * better:.0f}% of {len(d)}\nmedian Δ = {d.median():+.3f}",
                transform=ax.transAxes, ha="left", va="top", fontsize=7.5,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.8", lw=0.5))
        ax.set_xlim(lo - pad, hi + pad); ax.set_ylim(lo - pad, hi + pad); ax.set_aspect("equal")
        ax.set_title(f"{MOD_LABEL.get(mod, mod)} · {st}", fontsize=9, loc="left")
        ax.set_xlabel(f"{'C' if metric == 'c' else 'IBS'}, {nb}", fontsize=8); ax.set_ylabel(f"{'C' if metric == 'c' else 'IBS'}, {na}", fontsize=8)
        ax.tick_params(labelsize=7)
    hs = [mpl.lines.Line2D([], [], marker="o", ls="", color=rs.TCOL[c], label=rs.short(c)) for c in rs.TG]
    hs += [mpl.lines.Line2D([], [], marker="o", ls="", color="0.6", mec="k", ms=7, label="target mean")]
    fig.legend(handles=hs, loc="lower center", ncol=len(hs), frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, -0.08 if one_row else -0.01))
    above = "above" if metric == "c" else "below"
    fig.suptitle(f"Same episode, two adaptation methods: {na} (y) vs {nb} (x); points {above} the diagonal = {na} better",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    return fig


# ----------------------------------------------------------------------------- Kaplan–Meier risk groups
# Zero-shot vs adapted risk stratification of ONE representation (default MM_PFL) on every target, from the
# trainer's test_predictions.pkl (one dict per repetition: pids, time, event, base (n,), adapted (E, n), calib).
#   * patient level always (slide rows -> mean log-risk per patient, paired_bootstrap._patient_level): a patient
#     with two slides must not enter the KM twice;
#   * each model is dichotomised at ITS OWN cut-off (Cox log-risks of different models are not on a common scale);
#   * zero-shot = one model per split; adapted = E models per split (one per episode). The adapted curve is the
#     KM of the E episode assignments stacked with weight 1/E (`adapted='pooled'`, = the KM of the average
#     high/low composition), and the shaded band the pointwise spread of the E per-episode KM curves.
#     Tests (log-rank, Cox HR of high vs low) are computed per (split, episode) only, never on stacked rows,
#     because the stacked rows repeat the same patients.
KM_GCOL = {"high": "#B2182B", "low": "#2166AC"}          # risk-group colours (red / blue)
KM_LS = {"zero-shot": "-", "adapted": "--"}              # line style = model (full = zero-shot, dashed = adapted)
KM_GLAB = {"high": "high risk", "low": "low risk"}
_KM_TIME = {"days": 1.0, "months": 30.4375, "years": 365.25}


def km_run_rows(tab, rep="MM_PFL", method="full", targets=None, level="slide"):
    """
    The rows of load_method_runs / results_story.adaptation_delta_ci used by the KM functions: ONE row per target
    for (rep, adaptation_method, level). `level` only picks one of the two rows every run has (slide / patient: same
    pred_path), so no run is read twice. Raises if no run matches, if a target has several runs (reruns / several
    experiment folders: same rule as results_story.fig1_table), or if the contrastive flag disagrees with the rep
    (rep 'MM_*' must only contain Cox-only multimodal runs, 'MMcontr_*' only contrastive ones).
    """
    if level not in ("slide", "patient"):
        raise ValueError("level must be 'slide' or 'patient'")
    t = tab[(tab.rep == rep) & (tab.adaptation_method == method) & (tab.level == level)]
    if "contrastive" in t and len(t):
        want = rep.split("_", 1)[0] == "MMcontr"
        bad = t[t.contrastive.fillna(False).astype(bool) != want]
        if len(bad):
            raise ValueError(f"{rep}: {len(bad)} run(s) with contrastive={not want}:\n" + bad[["cohort", "run"]].to_string(index=False))
    if targets is not None:
        t = t[t.cohort.isin(targets)]
    if t.empty:
        have = sorted(set(tab.loc[tab.rep == rep, "adaptation_method"].dropna()))
        raise ValueError(f"no run for rep={rep!r}, adaptation_method={method!r} (methods with runs for {rep}: {have})")
    dup = t[t.duplicated("cohort", keep=False)]
    if len(dup):
        raise ValueError(f"several runs per target for {rep} / {method}; filter tab first:\n"
                         + dup[["cohort", "run"]].to_string(index=False))
    order = {c: i for i, c in enumerate(rs.TG)}
    return t.assign(_o=t.cohort.map(order).fillna(len(order))).sort_values(["_o", "cohort"]).drop(columns="_o")


def km_runs(tab, rep="MM_PFL", method="full", targets=None, level="slide"):
    """{target cohort: test_predictions.pkl} of one representation and adaptation method (see km_run_rows)."""
    t = km_run_rows(tab, rep=rep, method=method, targets=targets, level=level)
    return dict(zip(t.cohort, t.pred_path))


def _pt(pids, risk, event, time, unit="patient"):
    """(ids, risk, event, time) at the KM unit: 'patient' = one row per patient (mean log-risk of its slides, as the
    trainer's patient-level C); 'slide' = the trainer's slide rows unchanged (as the slide-level C / W&B metric)."""
    if unit == "slide":
        return (np.asarray(pids).astype(str), np.asarray(risk, dtype=np.float64), np.asarray(event),
                np.asarray(time, dtype=np.float64))
    if unit != "patient":
        raise ValueError("unit must be 'patient' or 'slide'")
    from camel.training.paired_bootstrap import _patient_level
    return _patient_level(pids, risk, event, time)


def _cutoff(risk_test, rep_preds, which, e, threshold, q, unit="patient"):
    """Cut-off of one model: q-quantile of its patient-level risks on the test rows ('test_median') or on the
    adaptation-episode rows ('episode_median': adapted model e -> its own episode e; zero-shot -> every episode
    patient of the split, i.e. the labelled target training patients the few-shot protocol may use);
    a number = fixed cut-off on the log-risk scale."""
    if not isinstance(threshold, str):
        return float(threshold)
    if threshold == "test_median":
        return float(np.quantile(risk_test, q))
    if threshold != "episode_median":
        raise ValueError("threshold must be 'test_median', 'episode_median' or a number")
    cal = rep_preds.get("calib") or []
    if not cal:
        raise ValueError("threshold='episode_median' needs the episode rows (preds['calib']); this run was evaluated "
                         "before the trainer saved them -> use threshold='test_median'")
    if which == "adapted":
        c = cal[e]
        return float(np.quantile(_pt(c["pids"], c["adapted"], c["event"], c["time"], unit)[1], q))
    pid = np.concatenate([np.asarray(c["pids"]).astype(str) for c in cal])
    rk = np.concatenate([np.asarray(c["base"], dtype=np.float64) for c in cal])
    ev = np.concatenate([np.asarray(c["event"]) for c in cal])
    tm = np.concatenate([np.asarray(c["time"], dtype=np.float64) for c in cal])
    if unit == "slide":                                         # one row per episode slide, each slide once
        _, first = np.unique(np.char.add(pid, np.char.add("|", np.round(tm, 6).astype(str))), return_index=True)
        return float(np.quantile(rk[np.sort(first)], q))
    return float(np.quantile(_pt(pid, rk, ev, tm)[1], q))      # unique episode patients (same base risk in every episode)


def km_assign(preds, split=0, adapted="pooled", threshold="test_median", q=0.5, unit="patient"):
    """
    High / low risk group of every test patient, for the zero-shot model and the adapted model(s).

    Args:
        preds     : test_predictions.pkl content (list, one dict per repetition) or its path.
        split     : repetition index (0 = seed-333 split, the historical fixed split) or 'all' (every split; curves
                    weight each split equally, tests stay per split).
        adapted   : 'pooled' (every episode model, weight 1/E), 'mean_risk' (one assignment from the per-patient
                    mean log-risk over the E episode models = episode ensemble) or an int (one episode).
        threshold : 'test_median' (default, label-free: q-quantile of the model's own test risks -> balanced groups),
                    'episode_median' (q-quantile of the model's risks on the adaptation episode, no test information)
                    or a number (log-risk cut-off).
        q         : quantile of the cut-off (0.5 = median); patients with risk > cut-off are 'high'.
        unit      : 'patient' (default: one row per patient, mean log-risk of its slides; the KM / log-rank / Cox
                    then count every patient once) or 'slide' (the trainer's slide rows, i.e. the rows of the
                    slide-level C-index; a patient with k slides enters k times, so log-rank / Cox p-values and
                    CIs are anti-conservative for cohorts with several slides per patient).
    Returns:
        DataFrame: split, model ('zero-shot' | 'adapted'), episode (-1 for zero-shot / mean_risk), pid, time, event,
        risk, cutoff, group ('high' | 'low'), w (curve weight: sums to the mean test-set size per model).
    """
    if isinstance(preds, (str, os.PathLike)):
        preds = pd.read_pickle(preds)
    splits = range(len(preds)) if split == "all" else [int(split)]
    if adapted == "mean_risk" and threshold == "episode_median":
        raise ValueError("adapted='mean_risk' has no single episode: use threshold='test_median' or a number")
    rows = []
    for s in splits:
        P = preds[s]
        upid, r0, ev, tm = _pt(P["pids"], P["base"], P["event"], P["time"], unit)
        A = np.atleast_2d(np.asarray(P["adapted"], dtype=np.float64))
        ra = np.stack([_pt(P["pids"], a, P["event"], P["time"], unit)[1] for a in A])  # (E, n_rows)
        models = [("zero-shot", -1, r0)]
        if adapted == "pooled":
            models += [("adapted", e, ra[e]) for e in range(len(ra))]
        elif adapted == "mean_risk":
            models += [("adapted", -1, ra.mean(0))]
        else:
            models += [("adapted", int(adapted), ra[int(adapted)])]
        n_ad = sum(m == "adapted" for m, _, _ in models)
        for m, e, r in models:
            which = "base" if m == "zero-shot" else "adapted"
            cut = _cutoff(r, P, which, e, threshold, q, unit)
            w = 1.0 / (len(splits) * (1 if m == "zero-shot" else n_ad))
            rows.append(pd.DataFrame(dict(split=s, model=m, episode=e, pid=upid, time=np.asarray(tm, dtype=float),
                                          event=np.asarray(ev).astype(int), risk=r, cutoff=cut,
                                          group=np.where(r > cut, "high", "low"), w=w)))
    out = pd.concat(rows, ignore_index=True)
    out.attrs.update(split=split, adapted=adapted, threshold=threshold, q=q, unit=unit)
    return out


def _km_curve(time, event, w=None):
    """Weighted product-limit estimate: (t, S(t)) as a right-continuous step function starting at (0, 1)."""
    time, event = np.asarray(time, dtype=float), np.asarray(event).astype(bool)
    w = np.ones_like(time) if w is None else np.asarray(w, dtype=float)
    ut = np.unique(time[event])
    if ut.size == 0:
        return np.array([0.0]), np.array([1.0])
    d = np.array([w[event & (time == t)].sum() for t in ut])
    n = np.array([w[time >= t].sum() for t in ut])
    return np.r_[0.0, ut], np.r_[1.0, np.cumprod(1.0 - d / n)]


def _step_at(t, S, grid):
    return S[np.searchsorted(t, grid, side="right") - 1]


def _group_test(g):
    """Log-rank test and Cox HR (high vs low) of one model's assignment (one split, one episode)."""
    from lifelines import CoxPHFitter
    from lifelines.statistics import logrank_test
    h, l = g[g.group == "high"], g[g.group == "low"]
    out = dict(n_high=len(h), n_low=len(l), ev_high=int(h.event.sum()), ev_low=int(l.event.sum()),
               logrank_chi2=np.nan, logrank_p=np.nan, hr=np.nan, hr_lo=np.nan, hr_hi=np.nan)
    if len(h) == 0 or len(l) == 0 or g.event.sum() == 0:
        return out
    lr = logrank_test(h.time, l.time, h.event, l.event)
    out.update(logrank_chi2=float(lr.test_statistic), logrank_p=float(lr.p_value))
    if h.event.sum() and l.event.sum():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                cph = CoxPHFitter().fit(pd.DataFrame(dict(time=g.time, event=g.event, high=(g.group == "high").astype(float))),
                                        "time", "event")
            ci = np.exp(cph.confidence_intervals_.loc["high"].values)
            out.update(hr=float(np.exp(cph.params_["high"])), hr_lo=float(ci[0]), hr_hi=float(ci[1]))
        except Exception:                                   # pragma: no cover  (separation / convergence)
            pass
    return out


def _rmst(t, S, tau):
    """Restricted mean survival time up to tau of a step function (t, S) starting at (0, 1)."""
    edges = np.r_[t, np.inf]
    seg = np.clip(np.minimum(edges[1:], tau) - edges[:-1], 0, None)
    return float((S * seg).sum())


def km_stats(assign, tau=5 * 365.25):
    """One row per (cohort, [method,] split, model, episode): group sizes / events, log-rank chi2 and p, Cox HR
    (high vs low) with 95 % CI, median survival time (days) of each group, and the restricted mean survival time up
    to tau (days; capped at the last follow-up of that test set) of each group with drmst = RMST_low − RMST_high
    (days; > 0 = the low-risk group lives longer = area between the two KM curves). Every test is on distinct
    patients. dlogHR_vs_zs = log HR(adapted, episode e) − log HR(zero-shot) on the same split (adapted rows)."""
    from lifelines import KaplanMeierFitter
    keys = [k for k in ("cohort", "method", "split", "model", "episode") if k in assign]
    rows = []
    for k, g in assign.groupby(keys, sort=False):
        r = dict(zip(keys, k if isinstance(k, tuple) else (k,)), cutoff=g.cutoff.iloc[0], **_group_test(g))
        tau_g = min(tau, g.time.max())
        for grp in ("high", "low"):
            gg = g[g.group == grp]
            r[f"median_{grp}"] = (KaplanMeierFitter().fit(gg.time, gg.event).median_survival_time_ if len(gg) else np.nan)
            r[f"rmst_{grp}"] = _rmst(*_km_curve(gg.time, gg.event), tau_g) if len(gg) else np.nan
        r.update(tau=tau_g, drmst=r["rmst_low"] - r["rmst_high"])
        rows.append(r)
    out = pd.DataFrame(rows)
    zk = [k for k in ("cohort", "method", "split") if k in out]
    zs = out[out.model == "zero-shot"].set_index(zk).hr
    out["dlogHR_vs_zs"] = np.where(out.model == "adapted",
                                   np.log(out.hr) - np.log(zs.reindex(pd.MultiIndex.from_frame(out[zk])).values), np.nan)
    return out


def km_summary(stats, alpha=0.05):
    """
    One row per (cohort, [method,] model): number of tests (splits x episodes), median HR [IQR over tests], median
    log-rank p, the number of tests with p < alpha and HR > 1 (n_sig) and with HR < 1 (n_reversed), median ΔRMST
    (days) [IQR], and for the adapted rows the median Δlog HR vs zero-shot and the share of episodes in which the
    HR increased; with a single test (one split, zero-shot) its HR 95 % CI and p.
    """
    keys = [k for k in ("cohort", "method", "model") if k in stats]
    rows = []
    for k, g in stats.groupby(keys, sort=False):
        r = dict(zip(keys, k if isinstance(k, tuple) else (k,)), n_tests=len(g),
                 hr_median=g.hr.median(), hr_q25=g.hr.quantile(0.25), hr_q75=g.hr.quantile(0.75),
                 p_median=g.logrank_p.median(), n_sig=int(((g.logrank_p < alpha) & (g.hr > 1)).sum()),
                 n_reversed=int((g.hr < 1).sum()),
                 drmst_median=g.drmst.median(), drmst_q25=g.drmst.quantile(0.25), drmst_q75=g.drmst.quantile(0.75),
                 dlogHR_median=g.dlogHR_vs_zs.median() if "dlogHR_vs_zs" in g else np.nan,
                 frac_hr_up=(g.dlogHR_vs_zs > 0).mean() if "dlogHR_vs_zs" in g and g.dlogHR_vs_zs.notna().any() else np.nan)
        if len(g) == 1:
            r.update(hr_lo=g.hr_lo.iloc[0], hr_hi=g.hr_hi.iloc[0], p=g.logrank_p.iloc[0])
        rows.append(r)
    out = pd.DataFrame(rows)
    out.attrs["alpha"] = alpha
    return out


def km_risk_groups(tab=None, rep="MM_PFL", method="full", targets=None, paths=None, level="slide", split=0,
                   adapted="pooled", threshold="test_median", q=0.5, alpha=0.05, tau_years=5.0, unit="patient"):
    """
    Kaplan–Meier risk stratification (high vs low predicted risk) of one representation on every target, zero-shot
    vs after few-shot adaptation with `method`.

    Args:
        tab     : output of load_method_runs / adaptation_delta_ci (used for the run lookup, km_runs); or
        paths   : {target: test_predictions.pkl} given directly (tab ignored).
        rep, method, targets, level : run selection (level only selects the table rows; the KM is patient level).
        split, adapted, threshold, q, unit : see km_assign.
        tau_years : horizon of the RMST (km_stats).
    Returns:
        dict(assign = km_assign rows + cohort, stats = km_stats, summary = km_summary, runs = the tab rows used (one
             per target; None with paths=), rep, method, split, adapted, threshold, q, unit, paths, alpha, tau_years).
        Check the inputs with km_check(km, tab): recomputes the slide-level C of the rows used and compares it with tab.
    """
    runs = None
    if paths is None:
        runs = km_run_rows(tab, rep=rep, method=method, targets=targets, level=level)
        paths = dict(zip(runs.cohort, runs.pred_path))
    parts = [km_assign(p, split=split, adapted=adapted, threshold=threshold, q=q, unit=unit).assign(cohort=c)
             for c, p in paths.items()]
    assign = pd.concat(parts, ignore_index=True)
    st = km_stats(assign, tau=tau_years * 365.25)
    return dict(assign=assign, stats=st, summary=km_summary(st, alpha=alpha), runs=runs, rep=rep, method=method,
                split=split, adapted=adapted, threshold=threshold, q=q, unit=unit, paths=paths, alpha=alpha,
                tau_years=tau_years)


def km_check(km, tab, tol=1e-4):
    """
    Input check of km_risk_groups / km_risk_groups_methods: for every run used, recompute the SLIDE-level Harrell C
    (paired_bootstrap.cindex, the trainer's metric) of the zero-shot model and of the adapted models (mean over the
    episodes) on exactly the splits the KM uses, and compare with the slide row of `tab` (split 0: c_base_rep0 /
    c_adapted_rep0; split='all': c_base / c_adapted = mean over splits). Also reports the slide / patient counts and
    whether the run is contrastive. ok=False -> the KM does not read the predictions behind the table's C-index.
    """
    from camel.training.paired_bootstrap import cindex
    per = km["per_method"] if "per_method" in km else {km["method"]: km}
    rows = []
    for m, k in per.items():
        for c, pf in k["paths"].items():
            preds = pd.read_pickle(pf)
            splits = range(len(preds)) if k["split"] == "all" else [int(k["split"])]
            cb = [cindex(preds[s_]["base"], preds[s_]["event"], preds[s_]["time"]) for s_ in splits]
            ca = [np.mean([cindex(a, preds[s_]["event"], preds[s_]["time"]) for a in np.atleast_2d(preds[s_]["adapted"])])
                  for s_ in splits]
            t = tab[(tab.pred_path == pf) & (tab.level == "slide")]
            sfx = "" if k["split"] == "all" else "_rep0"
            tb = t[f"c_base{sfx}"].iloc[0] if len(t) == 1 and f"c_base{sfx}" in t else np.nan
            ta = t[f"c_adapted{sfx}"].iloc[0] if len(t) == 1 and f"c_adapted{sfx}" in t else np.nan
            if k["split"] != "all" and int(k["split"]) != 0:
                tb = ta = np.nan                                   # the table stores split 0 and the mean only
            P0 = preds[splits[0]]
            rows.append(dict(method=m, cohort=c, rep=k["rep"], split=k["split"], unit=k.get("unit", "patient"),
                             n_slides=len(P0["pids"]), n_patients=len(np.unique(np.asarray(P0["pids"]).astype(str))),
                             n_episodes=np.atleast_2d(P0["adapted"]).shape[0],
                             contrastive=bool(t.contrastive.iloc[0]) if len(t) == 1 and "contrastive" in t else None,
                             c_base_slide=np.mean(cb), c_base_tab=tb, c_adapted_slide=np.mean(ca), c_adapted_tab=ta,
                             n_tab_rows=len(t), run=t.run.iloc[0] if len(t) == 1 and "run" in t else None))
    out = pd.DataFrame(rows)
    out["ok"] = ((out.n_tab_rows == 1) & ((out.c_base_slide - out.c_base_tab).abs() <= tol)
                 & ((out.c_adapted_slide - out.c_adapted_tab).abs() <= tol))
    if not out.ok.all():
        warnings.warn("km_check: rows where the KM inputs do not reproduce the table's slide-level C:\n"
                      + out.loc[~out.ok, ["method", "cohort", "c_base_slide", "c_base_tab", "c_adapted_slide",
                                          "c_adapted_tab", "n_tab_rows"]].to_string(index=False))
    return out


# --- several adaptation methods of the same checkpoint
# colours / markers of the methods that are not in MCOL / MMK (lp_ft, llrd, lora, finetune); risk-group red / blue
# are avoided so that the method figures never reuse the KM group colours
KM_MCOL_EXTRA = {"lp_ft": "#1B9E77", "llrd": "#A6761D", "lora": "#E7298A", "finetune": "#666666"}
KM_MMK_EXTRA = {"lp_ft": "D", "llrd": "v", "lora": "P", "finetune": "X"}


def _mcol(m):
    return MCOL.get(m, KM_MCOL_EXTRA.get(m, "0.4"))


def _mmk(m):
    return MMK.get(m, KM_MMK_EXTRA.get(m, "o"))


def km_risk_groups_methods(tab=None, rep="MM_PFL", methods=None, targets=None, paths=None, level="slide", **kw):
    """
    km_risk_groups for every adaptation method of ONE representation (same checkpoint, same splits and episodes:
    the zero-shot groups must be identical across methods, checked here).

    Args:
        tab     : load_method_runs table; methods default = every method with runs for `rep` (ADAPT_METHOD_ORDER order).
        paths   : {method: {target: test_predictions.pkl}} instead of tab.
        **kw    : split, adapted, threshold, q, alpha, tau_years (km_risk_groups); the same for every method.
    Returns:
        dict(per_method = {method: km_risk_groups output}, assign / stats / summary = the per-method tables stacked
        with a column method, zero_shot_check (per target: methods, identical zero-shot groups), rep, methods,
        targets (shared by all methods) + the settings of km_risk_groups).
    """
    if paths is None:
        have = set(tab.loc[(tab.rep == rep) & (tab.level == level), "adaptation_method"].dropna())
        order = list(getattr(rs, "ADAPT_METHOD_ORDER", METHODS))
        methods = methods or sorted(have, key=lambda m: order.index(m) if m in order else len(order))
        miss = [m for m in methods if m not in have]
        if miss:
            raise ValueError(f"no run of {rep} for adaptation method(s) {miss}; available: {sorted(have)}")
        runs = {m: km_run_rows(tab, rep=rep, method=m, targets=targets, level=level) for m in methods}
        paths = {m: dict(zip(r.cohort, r.pred_path)) for m, r in runs.items()}
    else:
        runs = None
    methods = list(methods or paths)
    per = {m: km_risk_groups(rep=rep, method=m, paths=paths[m], **kw) for m in methods}
    if runs is not None:
        for m in methods:
            per[m]["runs"] = runs[m]
    shared = sorted(set.intersection(*[set(p) for p in paths.values()]),
                    key=lambda c: rs.TG.index(c) if c in rs.TG else len(rs.TG))
    if len(shared) < max(len(p) for p in paths.values()):
        warnings.warn(f"targets not run with every method are kept per method but left out of the comparisons: "
                      f"{sorted(set().union(*paths.values()) - set(shared))}")
    chk = []
    for c in shared:
        zs = []
        for m in methods:
            a_ = per[m]["assign"]
            zs.append(a_[(a_.cohort == c) & (a_.model == "zero-shot")][["split", "pid", "time", "event", "group"]]
                      .sort_values(["split", "pid", "group"], kind="stable").reset_index(drop=True))
        same = all(z.equals(zs[0]) for z in zs[1:])
        chk.append(dict(cohort=c, methods=",".join(methods), same_zero_shot=same))
    chk = pd.DataFrame(chk)
    if len(chk) and not chk.same_zero_shot.all():
        warnings.warn("zero-shot groups differ between methods (different checkpoint / split?) for "
                      f"{chk.loc[~chk.same_zero_shot, 'cohort'].tolist()}: each method keeps its own zero-shot")
    cat = lambda key: pd.concat([per[m][key].assign(method=m) for m in methods], ignore_index=True)
    first = per[methods[0]]
    return dict(per_method=per, assign=cat("assign"), stats=cat("stats"), summary=cat("summary"),
                zero_shot_check=chk, rep=rep, methods=methods, targets=shared,
                **{k: first[k] for k in ("split", "adapted", "threshold", "q", "unit", "alpha", "tau_years")})


def km_methods_table(kmm, digits=2):
    """Display table, one row per target x model (zero-shot once + every method): HR [95 % CI or IQR], log-rank
    p (zero-shot) or n episodes p < alpha, ΔRMST (months, low − high) and, for the adapted rows, median Δlog HR vs
    zero-shot and the share of episodes in which the HR increased."""
    s, a = kmm["summary"], kmm["alpha"]
    rows = []
    for c in kmm["targets"]:
        z = s[(s.cohort == c) & (s.model == "zero-shot")].iloc[0]
        rows.append(dict(target=rs.short(c), model="zero-shot", **_tab_cells(z, a, digits)))
        for m in kmm["methods"]:
            r = s[(s.cohort == c) & (s.model == "adapted") & (s.method == m)]
            if len(r):
                rows.append(dict(target=rs.short(c), model=mname(m), **_tab_cells(r.iloc[0], a, digits)))
    out = pd.DataFrame(rows)
    out.attrs["note"] = (f"HR = Cox hazard ratio high vs low predicted risk; adapted: median [IQR] over the "
                         f"split x episode tests; ΔRMST = RMST(low) − RMST(high), τ = {kmm['tau_years']:g} y "
                         f"(capped at the last follow-up); Δlog HR vs zero-shot paired on the split.")
    return out


def _tab_cells(r, alpha, d):
    f = lambda v: "–" if pd.isna(v) else f"{v:.{d}f}"
    if r.n_tests == 1:
        hr = f"{f(r.hr_median)} [{f(r.get('hr_lo'))}, {f(r.get('hr_hi'))}]"
        sig = _fmt_p(r.get("p"))
    else:
        hr = f"{f(r.hr_median)} (IQR {f(r.hr_q25)}, {f(r.hr_q75)})"
        sig = f"p < {alpha:g}: {r.n_sig}/{r.n_tests}" + (f", HR < 1: {r.n_reversed}" if r.n_reversed else "")
    mo = _KM_TIME["months"]
    out = {"HR (high vs low)": hr, "log-rank": sig, "ΔRMST (months)": f(r.drmst_median / mo)}
    if r.n_tests > 1:
        out["ΔRMST (months)"] += f" (IQR {f(r.drmst_q25 / mo)}, {f(r.drmst_q75 / mo)})"
    out["Δlog HR vs ZS"] = "" if pd.isna(r.get("dlogHR_median", np.nan)) else f"{r.dlogHR_median:+.{d}f}"
    out["episodes HR ↑"] = "" if pd.isna(r.get("frac_hr_up", np.nan)) else f"{100 * r.frac_hr_up:.0f}%"
    return out


# --- drawing helpers (shared by the single- and multi-method figures)
def _fmt_p(p):
    return "–" if pd.isna(p) else ("p < 0.001" if p < 0.001 else f"p = {p:.3f}")


def _km_annotation(summ, model, alpha):
    """Short panel text: 'ZS  HR 1.52, p = 0.031' | 'AD  HR 1.31, p < 0.05: 3/10' (CIs / IQRs: km['summary'])."""
    r = summ[summ.model == model]
    if r.empty:
        return ""
    r = r.iloc[0]
    tag = "ZS" if model == "zero-shot" else "AD"
    if r.n_tests == 1:
        return f"{tag}  HR {r.hr_median:.2f}, {_fmt_p(r.p)}"
    return f"{tag}  HR {r.hr_median:.2f}, p < {alpha:g}: {r.n_sig}/{r.n_tests}"


def _draw_km(ax, g, k, tmax, band, ci, adapted_color=None):
    """KM curves of one target: zero-shot (full) and adapted (dashed) x high / low; band = episode percentiles.
    adapted_color: None -> risk-group colours for the adapted curves too."""
    grid = np.linspace(0, tmax * k, 400)
    for model in ("zero-shot", "adapted"):
        gm = g[g.model == model]
        one_split = gm.split.nunique() == 1
        for grp in ("high", "low"):
            gg = gm[gm.group == grp]
            if gg.empty:
                continue
            col = KM_GCOL[grp]
            t, S = _km_curve(gg.time, gg.event, gg.w)
            ax.step(np.r_[t, tmax * k] / k, np.r_[S, S[-1]], where="post", color=col, ls=KM_LS[model],
                    lw=1.5 if model == "zero-shot" else 1.3, zorder=3 if model == "zero-shot" else 4)
            if model == "zero-shot" and one_split:
                cens = gg[(gg.event == 0) & (gg.time <= tmax * k)]
                ax.plot(cens.time / k, _step_at(t, S, cens.time.values), "|", color=col, ms=3.5, mew=0.7, zorder=3)
                if ci:
                    from lifelines import KaplanMeierFitter
                    cdf = KaplanMeierFitter().fit(gg.time, gg.event).confidence_interval_survival_function_
                    ax.fill_between(cdf.index / k, cdf.iloc[:, 0], cdf.iloc[:, 1], step="post", color=col,
                                    alpha=0.10, lw=0, zorder=1)
            if model == "adapted" and band and gg.groupby(["split", "episode"]).ngroups > 1:
                curves = [_step_at(*_km_curve(ge.time, ge.event), grid) for _, ge in gg.groupby(["split", "episode"])]
                lo, hi = np.percentile(np.vstack(curves), band, axis=0)
                ax.fill_between(grid / k, lo, hi, step="post", color=col, alpha=0.14, lw=0, zorder=1)


def _style_km_ax(ax, tmax, time_unit, f_lab, first_col, xlabel=True):
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlim(0, tmax)
    ax.set_ylim(-0.02, 1.03)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=time_unit != "days"))
    ax.grid(axis="y", color="0.92", lw=0.6, zorder=0)
    if xlabel:
        ax.set_xlabel(f"time ({time_unit})", fontsize=f_lab, labelpad=1)
    if first_col:
        ax.set_ylabel("survival probability", fontsize=f_lab)
    else:
        ax.set_yticklabels([])


def _draw_at_risk(axr, ax, g, k, tmax, f_ann, first_col, rows_ar):
    ticks = [x for x in ax.get_xticks() if -1e-9 <= x <= tmax + 1e-9]
    ax.set_xticks(ticks)
    axr.set_xlim(ax.get_xlim()); axr.set_ylim(len(rows_ar) - 0.5, -0.5)
    for j, (model, grp) in enumerate(rows_ar):
        gg = g[(g.model == model) & (g.group == grp)]
        for x in ticks:
            axr.text(x, j, f"{gg.w[gg.time >= x * k].sum():.0f}", ha="center", va="center", fontsize=f_ann,
                     color=KM_GCOL[grp])
    axr.set_xticks([]); axr.set_yticks(range(len(rows_ar)))
    axr.set_yticklabels([f"{'ZS' if m == 'zero-shot' else 'AD'} {g_}" for m, g_ in rows_ar] if first_col else [],
                        fontsize=f_ann)
    for lab, (m, g_) in zip(axr.get_yticklabels(), rows_ar):
        lab.set_color(KM_GCOL[g_])
    axr.tick_params(axis="y", length=0, pad=11)
    for s_ in axr.spines.values():
        s_.set_visible(False)
    if first_col:
        axr.set_title("number at risk", fontsize=f_ann, loc="left", color="0.3", style="italic", pad=1, x=-0.05,
                      ha="right")


def _km_legend(fig, H, f_tick, method_label, band, adapted):
    hs = [mpl.lines.Line2D([], [], color=KM_GCOL[g_], lw=1.6, label=KM_GLAB[g_]) for g_ in ("high", "low")]
    hs += [mpl.lines.Line2D([], [], color="0.25", ls=KM_LS["zero-shot"], lw=1.5, label="zero-shot (ZS)"),
           mpl.lines.Line2D([], [], color="0.25", ls=KM_LS["adapted"], lw=1.3, label=f"{method_label} (AD)")]
    if band and adapted == "pooled":
        hs.append(mpl.patches.Patch(color="0.5", alpha=0.3, lw=0, label=f"AD episodes, {band[0]}–{band[1]}th pct"))
    fig.legend(handles=hs, loc="upper left", ncol=len(hs), frameon=False, fontsize=f_tick,
               bbox_to_anchor=(0.005, 1 - 0.28 / H), handlelength=2.0, columnspacing=1.0, handletextpad=0.4,
               borderaxespad=0)


def _km_title(km, extra=""):
    mod, st = km["rep"].split("_", 1)
    thr = km["threshold"].replace("_", " ") if isinstance(km["threshold"], str) else f"cut-off {km['threshold']}"
    sp = "all splits" if km["split"] == "all" else f"split {km['split']}"
    qs = "" if km["q"] == 0.5 else f", q = {km['q']}"
    un = "" if km.get("unit", "patient") == "patient" else "; slide rows"
    return f"{MOD_LABEL.get(mod, mod)} · {st}: high vs low predicted risk{extra} ({thr}{qs}; {sp}{un})"


def _target_title(g, c):
    zs = g[g.model == "zero-shot"]
    return (f"{rs.short(c)}  (n = {zs.groupby('split').pid.nunique().mean():.0f}, "
            f"{zs.drop_duplicates(['split', 'pid']).groupby('split').event.sum().mean():.0f} events)")


# def plot_km_risk_groups(km, targets=None, time_unit="years", t_max=None, band=(25, 75), at_risk=True, ncols=None,
#                         width=7.2, panel_h=1.9, ci=False, title=None, fs=(9, 8, 7)):
#     """
#     One panel per target: KM curves of the high (red) and low (blue) predicted-risk groups, zero-shot model (full
#     line) and adapted model (dashed). Shaded band (adapted='pooled'): `band` percentiles of the per-episode adapted
#     curves (None = off). Panel text: Cox HR high vs low and log-rank p (zero-shot: the split's single test; adapted:
#     median HR over the episode tests and how many have p < alpha with HR > 1; CIs / IQRs are in km['summary']).
#     Optional number-at-risk table under each panel (adapted: mean over episodes / splits; zero-shot with
#     split='all': mean over splits). Tick marks = censored patients (zero-shot, single split).

#     km        : output of km_risk_groups.
#     time_unit : 'days' | 'months' | 'years' (times are stored in days).
#     t_max     : x-axis limit in `time_unit` (None = longest follow-up of that target).
#     ci        : 95 % CI band of the zero-shot curves (lifelines; single split only).
#     fs        : (titles/labels, ticks/legend, annotations) font sizes in pt.
#     """
#     A, summ, alpha = km["assign"], km["summary"], km.get("alpha", 0.05)
#     targets = list(targets or dict.fromkeys(A.cohort))
#     f_lab, f_tick, f_ann = fs
#     k = _KM_TIME[time_unit]
#     n = len(targets)
#     ncols = ncols or min(n, 3)
#     nrows = int(np.ceil(n / ncols))
#     rows_ar = [("zero-shot", "high"), ("zero-shot", "low"), ("adapted", "high"), ("adapted", "low")]
#     ar_h = 0.13 * len(rows_ar) if at_risk else 0.0
#     cell_h = panel_h + (ar_h + 0.42 if at_risk else 0.0) + 0.75          # + title / x label / table gap
#     top_in, bot_in = 0.75, 0.15
#     fig = plt.figure(figsize=(width, cell_h * nrows + top_in + bot_in))
#     H = fig.get_figheight()
#     outer = fig.add_gridspec(nrows, ncols, left=0.14 if at_risk else 0.09, right=0.99, top=1 - top_in / H,
#                              bottom=bot_in / H, hspace=0.75 / (cell_h - 0.75), wspace=0.12)
#     axes, ar_axes = [], []
#     with mpl.rc_context({"font.size": f_tick, "xtick.labelsize": f_tick, "ytick.labelsize": f_tick,
#                          "axes.linewidth": 0.8}):
#         for i, c in enumerate(targets):
#             cell = outer[i // ncols, i % ncols]
#             if at_risk:
#                 sg = cell.subgridspec(2, 1, height_ratios=[panel_h, ar_h], hspace=0.42 / ((panel_h + ar_h) / 2))
#                 ax, axr = fig.add_subplot(sg[0]), fig.add_subplot(sg[1])
#             else:
#                 ax, axr = fig.add_subplot(cell), None
#             axes.append(ax); ar_axes.append(axr)
#             g = A[A.cohort == c]
#             tmax = t_max if t_max is not None else g.time.max() / k
#             _draw_km(ax, g, k, tmax, band, ci)
#             txt = "\n".join(s for s in (_km_annotation(summ[summ.cohort == c], m, alpha) for m in ("zero-shot", "adapted")) if s)
#             ax.text(0.98, 0.97, txt, transform=ax.transAxes, ha="right", va="top", fontsize=f_ann, color="0.15",
#                     linespacing=1.35, bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.0), zorder=6)
#             ax.set_title(_target_title(g, c), fontsize=f_lab, loc="left", pad=3)
#             _style_km_ax(ax, tmax, time_unit, f_lab, i % ncols == 0)
#             if axr is not None:
#                 _draw_at_risk(axr, ax, g, k, tmax, f_ann, i % ncols == 0, rows_ar)
#         _km_legend(fig, H, f_tick, f"adapted, {km['method']}", band, km["adapted"])
#         fig.suptitle(title if title is not None else _km_title(km), x=0.005, y=1 - 0.05 / H, ha="left", va="top",
#                      fontsize=f_lab)
#     fig.km_axes, fig.km_at_risk_axes = axes, ar_axes
#     return fig


def plot_km_methods_grid(kmm, targets=None, methods=None, time_unit="years", t_max=None, band=(25, 75),
                         panel_w=None, panel_h=1.9, ci=False, title=None, fs=(14, 12, 11), orient="methods_as_rows",
                         width=None, n_markers=5):
    """
    KM of the high / low predicted-risk groups for every target x adaptation method: in every panel the zero-shot
    KM (full lines, open circles; identical across the methods of a target) and the KM after adaptation with that
    method (dashed, filled diamonds; band = `band` percentiles of the per-episode KM curves). One line of text in a
    strip above S = 1 (never covers a curve): median HR, (tests with log-rank p < alpha / tests), ZS and AD.
    orient : 'methods_as_rows' (default: rows = methods, columns = targets — wide and short) or
             'targets_as_rows' (rows = targets, columns = methods — the previous layout).
    width  : figure width in inches (default 15 for methods_as_rows, 11 for targets_as_rows; panel_w derived from it
             unless given); panel_h in inches; fs in pt.
    kmm : output of km_risk_groups_methods.
    """
    methods = list(methods or kmm["methods"])
    targets = list(targets or kmm["targets"])
    f_lab, f_tick, f_ann = fs
    k = _KM_TIME[time_unit]
    A, S, alpha = kmm["assign"], kmm["summary"], kmm["alpha"]
    by_m = orient == "methods_as_rows"
    rows_, cols_ = (methods, targets) if by_m else (targets, methods)
    nr, nc = len(rows_), len(cols_)
    L, R, T, B, HG, WG = 1.15, 0.12, 1.35, 0.62, 0.42 if by_m else 0.5, 0.2
    width = width or (15.0 if by_m else 11.0)
    pw = panel_w or (width - L - R - (nc - 1) * WG) / nc
    W, H = L + nc * pw + (nc - 1) * WG + R, T + nr * panel_h + (nr - 1) * HG + B
    NG = 400
    frac = np.linspace(0.1, 0.9, n_markers) if n_markers else np.array([])

    def hr_txt(sm):
        out = []
        for model, tag in (("zero-shot", "ZS"), ("adapted", "AD")):
            r = sm[sm.model == model]
            if len(r):
                r = r.iloc[0]
                sig = ("–" if pd.isna(r.p) else "p<.001" if r.p < 0.001 else f"p={r.p:.3f}".replace("0.", ".", 1)) \
                    if r.n_tests == 1 else f"{r.n_sig}/{r.n_tests}"
                out.append(f"{tag} {r.hr_median:.2f} ({sig})")
        return "HR  " + "  ".join(out) if out else ""

    def curve(ax, gg, color, ls, lw, marker, mfc, tmax, z, j):
        t, Sv = _km_curve(gg.time, gg.event, gg.w)
        ax.step(np.r_[t, tmax * k] / k, np.r_[Sv, Sv[-1]], where="post", color=color, ls=ls, lw=lw, zorder=z)
        if frac.size:
            xm = (frac + (j - 1.5) * 0.025) * tmax                     # staggered between the 4 curves
            ax.plot(xm, _step_at(t, Sv, xm * k), marker, ls="", ms=6, mfc=mfc, mec=color, mew=1.3, zorder=z + 2)

    with mpl.rc_context({"font.size": f_tick, "xtick.labelsize": f_tick, "ytick.labelsize": f_tick,
                         "axes.linewidth": 0.9}):
        fig = plt.figure(figsize=(W, H))
        gs = fig.add_gridspec(nr, nc, left=L / W, right=1 - R / W, top=1 - T / H, bottom=B / H,
                              hspace=HG / panel_h, wspace=WG / pw)
        axes = np.empty((nr, nc), dtype=object)
        for i, rv in enumerate(rows_):
            for j, cv in enumerate(cols_):
                m, c = (rv, cv) if by_m else (cv, rv)
                tmax = t_max if t_max is not None else A[A.cohort == c].time.max() / k
                ax = axes[i, j] = fig.add_subplot(gs[i, j], sharex=axes[0, j] if (by_m and i) else None)
                g = A[(A.cohort == c) & (A.method == m)]
                grid = np.linspace(0, tmax * k, NG)
                for model, ls, lw, mk, z in (("zero-shot", "-", 2.0, "o", 4), ("adapted", "--", 1.8, "D", 5)):
                    gm = g[g.model == model]
                    for gi, grp in enumerate(("high", "low")):
                        gg = gm[gm.group == grp]
                        if gg.empty:
                            continue
                        col = KM_GCOL[grp]
                        curve(ax, gg, col, ls, lw, mk, "white" if model == "zero-shot" else col, tmax, z,
                              gi * 2 + (model == "adapted"))
                        if model == "zero-shot" and gm.split.nunique() == 1:          # censoring ticks
                            t_, S_ = _km_curve(gg.time, gg.event, gg.w)
                            cens = gg[(gg.event == 0) & (gg.time <= tmax * k)]
                            ax.plot(cens.time / k, _step_at(t_, S_, cens.time.values), "|", color=col, ms=5, mew=0.9,
                                    zorder=3)
                        if model == "zero-shot" and ci and gm.split.nunique() == 1:
                            from lifelines import KaplanMeierFitter
                            cdf = KaplanMeierFitter().fit(gg.time, gg.event).confidence_interval_survival_function_
                            ax.fill_between(cdf.index / k, cdf.iloc[:, 0], cdf.iloc[:, 1], step="post", color=col,
                                            alpha=0.10, lw=0, zorder=1)
                        if model == "adapted" and band and gg.groupby(["split", "episode"]).ngroups > 1:
                            cv_ = [_step_at(*_km_curve(ge.time, ge.event), grid) for _, ge in gg.groupby(["split", "episode"])]
                            lo, hi = np.percentile(np.vstack(cv_), band, axis=0)
                            ax.fill_between(grid / k, lo, hi, step="post", color=col, alpha=0.14, lw=0, zorder=1)
                sm = S[(S.cohort == c) & (S.method == m)]
                ytop = 1.0 + 1.75 * (f_ann - 1) / 72 / panel_h * 1.05 / 0.86     # headroom for one text line
                ax.text(0.015, 1.015, hr_txt(sm), transform=ax.get_yaxis_transform(), ha="left", va="bottom",
                        fontsize=f_ann - 1, color="0.15", zorder=8)
                ax.spines[["top", "right"]].set_visible(False)
                ax.spines["left"].set_bounds(0, 1)
                ax.set_xlim(0, tmax)
                ax.set_ylim(-0.02, ytop)
                ax.yaxis.set_major_locator(mpl.ticker.MultipleLocator(0.25))
                ax.yaxis.set_major_formatter(_fmt_tick(2))
                ax.yaxis.set_minor_locator(mpl.ticker.MultipleLocator(0.125))
                ax.tick_params(axis="y", which="minor", length=2.5)
                ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=time_unit != "days"))
                ax.grid(axis="y", which="major", color="0.88", lw=0.7, zorder=0)
                if j:
                    ax.tick_params(axis="y", labelleft=False)
                if by_m and i < nr - 1:
                    ax.tick_params(axis="x", labelbottom=False)
                # headers: column titles on the top row, row labels on the first column
                if i == 0:
                    if by_m:
                        zs = g[g.model == "zero-shot"]
                        n_pt = zs.groupby("split").pid.nunique().mean()
                        n_ev = zs.drop_duplicates(["split", "pid"]).groupby("split").event.sum().mean()
                        ax.set_title(rs.short(c), loc="left", fontsize=f_lab, fontweight="bold", pad=5)
                        ax.set_title(f"n = {n_pt:.0f} · {n_ev:.0f} events", loc="right", fontsize=f_ann - 0.5,
                                     color="0.3", pad=5)
                    else:
                        ax.set_title(mname(m), fontsize=f_lab, color=_mcol(m), fontweight="bold", pad=5)
                if j == 0:
                    if by_m:
                        ax.set_ylabel(r"$\bf{" + mname(m).replace("-", r"\text{-}") + "}$" + "\nsurvival",
                                      fontsize=f_tick + 1, linespacing=1.2, color=_mcol(m))
                    else:
                        ax.set_ylabel(f"{rs.short(c)}\nsurvival", fontsize=f_tick + 1, linespacing=1.2)
        fig.supxlabel(f"time ({time_unit})", fontsize=f_tick + 1, y=0.03 / H, va="bottom")
        hs = [mpl.lines.Line2D([], [], color=KM_GCOL[g_], lw=2.2, label=KM_GLAB[g_]) for g_ in ("high", "low")]
        hs += [mpl.lines.Line2D([], [], color="0.25", ls="-", lw=2.0, marker="o", ms=6, mfc="white", mew=1.3,
                                label="zero-shot (ZS)"),
               mpl.lines.Line2D([], [], color="0.25", ls="--", lw=1.8, marker="D", ms=6, mew=1.3,
                                label="adapted (AD)" + (", row method" if by_m else ", column method"))]
        if band and kmm["adapted"] == "pooled":
            hs.append(mpl.patches.Patch(color="0.5", alpha=0.3, lw=0, label=f"AD episodes, {band[0]}–{band[1]}th pct"))
        fig.legend(handles=hs, loc="upper left", ncol=len(hs), frameon=False, fontsize=f_tick, borderaxespad=0,
                   bbox_to_anchor=(0.004, 1 - 0.76 / H), handlelength=2.8, handletextpad=0.5, columnspacing=2.2)
        t0, sub = _km_title_parts(kmm, "Kaplan–Meier risk groups by adaptation method")
        _fig_header(fig, title or t0, sub + f"; panel text: median HR (tests with log-rank p < {alpha:g} / tests)",
                    f_lab + 1, f_ann)
        rend = fig.canvas.get_renderer()                      # shrink a strip text that is wider than its panel
        for ax in axes.ravel():
            for t in ax.texts:
                while t.get_window_extent(rend).x1 > ax.get_window_extent(rend).x1 and t.get_fontsize() > 7:
                    t.set_fontsize(t.get_fontsize() - 0.5)
    fig.km_axes = axes
    return fig


def plot_km_methods_separation(kmm, targets=None, methods=None, metrics=("hr", "drmst"), show_episodes=True,
                               width=14.0, panel_h=1.75, title=None, fs=(14, 12, 11), seed=0):
    """
    Quantitative comparison of the stratification across methods, one column group per target (+ 'median' =
    median over targets of the per-target medians):
      hr     : Cox HR high vs low (log axis; 1 = no separation): zero-shot open grey circle (95 % CI with one
               split), each method = median over the split x episode tests (method colour) with IQR bar and the
               individual episodes as small dots;
      drmst  : ΔRMST = RMST(low) − RMST(high) in months (0 = no separation), same encoding;
      dloghr : Δlog HR (adapted − zero-shot, paired per split): > 0 = adaptation sharpens the stratification.
    A method whose markers sit above the grey circle separates the risk groups better than the zero-shot model.
    kmm : output of km_risk_groups_methods. width / panel_h in inches; fs = (titles, ticks / legend, notes) in pt.
    """
    methods = list(methods or kmm["methods"])
    targets = list(targets or kmm["targets"])
    f_lab, f_tick, f_ann = fs
    st = kmm["stats"]
    mo = _KM_TIME["months"]
    head = {"hr": "Hazard ratio, high vs low risk", "drmst": f"Restricted mean survival gap (τ = {kmm['tau_years']:g} y)",
            "dloghr": "Change in log HR after adaptation"}
    lab = {"hr": "HR (log scale)", "drmst": "ΔRMST low − high\n(months)", "dloghr": "Δlog HR\n(adapted − ZS)"}
    cue = {"hr": "higher = better separation", "drmst": "higher = better separation",
           "dloghr": "> 0: adaptation sharpens separation"}
    val = {"hr": lambda d: d.hr, "drmst": lambda d: d.drmst / mo, "dloghr": lambda d: d.dlogHR_vs_zs}
    ref = {"hr": 1.0, "drmst": 0.0, "dloghr": 0.0}
    cols = targets + ["median"]
    nm = len(methods) + 1
    w = 0.84 / nm
    off = {"zero-shot": -0.42 + 0.5 * w, **{m: -0.42 + (i + 1.5) * w for i, m in enumerate(methods)}}
    rng = np.random.default_rng(seed)
    n = len(metrics)
    L, R, T, B, HG = 1.25, 0.12, 1.32, 0.60, 0.46
    H = T + n * panel_h + (n - 1) * HG + B
    with mpl.rc_context({"font.size": f_tick, "xtick.labelsize": f_tick, "ytick.labelsize": f_tick,
                         "axes.linewidth": 0.9}):
        fig, axes = plt.subplots(n, 1, figsize=(width, H), sharex=True, squeeze=False)
        axes = axes[:, 0]
        fig.subplots_adjust(left=L / width, right=1 - R / width, top=1 - T / H, bottom=B / H, hspace=HG / panel_h)
        for ax, met in zip(axes, metrics):
            ax.axhline(ref[met], color="0.35", lw=1.0, zorder=1)
            med = {mm: [] for mm in ["zero-shot"] + methods}
            for xi, c in enumerate(cols):
                if c == "median":
                    for mm, v in med.items():
                        if v and not (mm == "zero-shot" and met == "dloghr"):
                            ax.plot(xi + off[mm], np.nanmedian(v), "o" if mm == "zero-shot" else _mmk(mm), ms=9,
                                    mfc="white" if mm == "zero-shot" else _mcol(mm), mec="0.3" if mm == "zero-shot" else "k",
                                    mew=1.5 if mm == "zero-shot" else 0.7, zorder=4)
                    continue
                d = st[st.cohort == c]
                z = d[(d.model == "zero-shot") & (d.method == methods[0])]
                if met != "dloghr" and len(z):
                    zv = val[met](z).values
                    med["zero-shot"].append(np.nanmedian(zv))
                    if met == "hr" and len(z) == 1 and pd.notna(z.hr_lo.iloc[0]):
                        ax.plot([xi + off["zero-shot"]] * 2, [z.hr_lo.iloc[0], z.hr_hi.iloc[0]], color="0.55", lw=1.6, zorder=2)
                    elif len(zv) > 1:
                        ax.plot([xi + off["zero-shot"]] * 2, np.nanpercentile(zv, [25, 75]), color="0.55", lw=1.6, zorder=2)
                    ax.plot(xi + off["zero-shot"], np.nanmedian(zv), "o", ms=9, mfc="white", mec="0.3", mew=1.5, zorder=4)
                for m in methods:
                    a = d[(d.model == "adapted") & (d.method == m)]
                    if a.empty:
                        continue
                    v = val[met](a).values.astype(float)
                    v = v[np.isfinite(v)]
                    if v.size == 0:
                        continue
                    med[m].append(np.median(v))
                    xx = xi + off[m]
                    if show_episodes and v.size > 1:
                        ax.scatter(xx + rng.uniform(-0.3, 0.3, v.size) * w, v, s=11, color=_mcol(m), alpha=0.3,
                                   lw=0, zorder=2)
                    ax.plot([xx, xx], np.percentile(v, [25, 75]), color=_mcol(m), lw=3.2, solid_capstyle="butt", zorder=3)
                    ax.plot(xx, np.median(v), _mmk(m), ms=9 if _mmk(m) != "s" else 8, color=_mcol(m), mec="k",
                            mew=0.7, zorder=4)
            if met == "hr":
                ax.set_yscale("log")
            ax.set_ylabel(lab[met], fontsize=f_tick + 1, linespacing=1.1)
            ax.grid(axis="y", which="major", color="0.88", lw=0.7, zorder=0)
            ax.axvspan(len(cols) - 1.5, len(cols) - 0.5, color="0.94", lw=0, zorder=0)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_title(head[met], loc="left", fontsize=f_lab - 1, fontweight="bold", pad=5)
            ax.set_title(cue[met], loc="right", fontsize=f_ann, color="0.35", style="italic", pad=5)
            ax.tick_params(axis="y", which="minor", length=2.5)
        for ax, met in zip(axes, metrics):                       # ticks need the final limits and layout
            (_log_yticks if met == "hr" else _dense_yticks)(ax, f_tick)
        axes[-1].set_xticks(range(len(cols)))
        axes[-1].set_xticklabels([rs.short(c) if c != "median" else "median over\ntargets" for c in cols],
                                 fontsize=f_tick, linespacing=1.0)
        axes[-1].get_xticklabels()[-1].set_fontweight("bold")
        axes[-1].set_xlim(-0.55, len(cols) - 0.45)
        for a in axes:
            a.tick_params(axis="x", length=0, pad=5)
        fig.align_ylabels(axes)
        for a, letter in zip(axes, "ABCD"):
            a.text(-L / width * 0.98 / a.get_position().width, 1.0, letter, transform=a.transAxes, ha="left",
                   va="bottom", fontsize=f_lab + 2, fontweight="bold")
        hs = [mpl.lines.Line2D([], [], marker="o", ls="", ms=9, mfc="white", mec="0.3", mew=1.5, label="zero-shot")]
        hs += [mpl.lines.Line2D([], [], marker=_mmk(m), ls="", ms=9, color=_mcol(m), mec="k", mew=0.7, label=mname(m))
               for m in methods]
        hs.append(mpl.lines.Line2D([], [], color="0.4", lw=3.2, label="IQR over episodes"))
        if show_episodes:
            hs.append(mpl.lines.Line2D([], [], marker="o", ls="", ms=4.5, color="0.4", alpha=0.5, label="one episode"))
        fig.legend(handles=hs, loc="upper left", ncol=len(hs), frameon=False, fontsize=f_tick, borderaxespad=0,
                   bbox_to_anchor=(0.004, 1 - 0.74 / H), handletextpad=0.5, columnspacing=2.4)
        t0, sub = _km_title_parts(kmm, "risk-group separation by adaptation method")
        _fig_header(fig, title or t0, sub, f_lab + 1, f_ann)
    return fig


def plot_km_methods_gap(kmm, targets=None, methods=None, time_unit="years", t_max=None, band=(25, 75), ncols=None,
                        width=15.0, panel_h=2.7, title=None, fs=(14, 12, 11), n_markers=6):
    """
    One panel per target: survival gap S_low(t) − S_high(t) between the predicted low- and high-risk groups
    (the vertical distance between the two KM curves; its area up to τ is ΔRMST): zero-shot black full line, each
    adaptation method dashed in its colour (pooled over episodes) with the `band` percentiles of the per-episode
    gaps. Overlays every method on the same axes; above the black line = that method separates better at time t.
    Markers (n_markers per curve, staggered between curves) identify the lines without relying on colour.
    ncols : default = all targets in one row (up to 5), else 3. width / panel_h in inches; fs in pt.
    """
    methods = list(methods or kmm["methods"])
    targets = list(targets or kmm["targets"])
    f_lab, f_tick, f_ann = fs
    k = _KM_TIME[time_unit]
    A = kmm["assign"]
    n = len(targets)
    ncols = ncols or (n if n <= 5 else 3)
    nrows = int(np.ceil(n / ncols))
    L, R, T, B, HG, WG = 1.15, 0.12, 1.40, 0.62, 0.75, 0.22
    pw = (width - L - R - (ncols - 1) * WG) / ncols
    H = T + nrows * panel_h + (nrows - 1) * HG + B

    def gap(g, grid, w=True):
        h, l = g[g.group == "high"], g[g.group == "low"]
        if h.empty or l.empty:
            return np.full(grid.size, np.nan)
        return (_step_at(*_km_curve(l.time, l.event, l.w if w else None), grid)
                - _step_at(*_km_curve(h.time, h.event, h.w if w else None), grid))

    NG = 400
    series = ["zero-shot"] + methods

    def mk_idx(j):                                        # staggered marker positions, curve j of len(series)
        base = np.linspace(0.06, 0.94, n_markers) * (NG - 1)
        return np.clip((base + (j - (len(series) - 1) / 2) * 0.035 * NG).round().astype(int), 0, NG - 1)

    with mpl.rc_context({"font.size": f_tick, "xtick.labelsize": f_tick, "ytick.labelsize": f_tick,
                         "axes.linewidth": 0.9}):
        fig, axes = plt.subplots(nrows, ncols, figsize=(width, H), squeeze=False, sharey=True)
        fig.subplots_adjust(left=L / width, right=1 - R / width, top=1 - T / H, bottom=B / H,
                            hspace=HG / panel_h, wspace=WG / pw)
        for ax in axes.ravel()[n:]:
            ax.set_visible(False)
        for i, (ax, c) in enumerate(zip(axes.ravel(), targets)):
            gc = A[A.cohort == c]
            tmax = t_max if t_max is not None else gc.time.max() / k
            grid = np.linspace(0, tmax * k, NG)
            ax.axhline(0, color="0.45", lw=1.0, zorder=1)
            z = gc[(gc.model == "zero-shot") & (gc.method == methods[0])]
            gz = gap(z, grid)
            ax.step(grid / k, gz, where="post", color="k", lw=2.0, zorder=5)
            ax.plot(grid[mk_idx(0)] / k, gz[mk_idx(0)], "o", ls="", ms=7, mfc="white", mec="k", mew=1.4, zorder=6)
            for j, m in enumerate(methods, 1):
                a = gc[(gc.model == "adapted") & (gc.method == m)]
                if a.empty:
                    continue
                ga = gap(a, grid)
                ax.step(grid / k, ga, where="post", color=_mcol(m), ls="--", lw=1.8, zorder=4)
                ax.plot(grid[mk_idx(j)] / k, ga[mk_idx(j)], _mmk(m), ls="", ms=7 if _mmk(m) != "s" else 6.3,
                        color=_mcol(m), mec="k", mew=0.6, zorder=6)
                if band and a.groupby(["split", "episode"]).ngroups > 1:
                    G = np.vstack([gap(ge, grid, w=False) for _, ge in a.groupby(["split", "episode"])])
                    lo, hi = np.nanpercentile(G, band, axis=0)
                    ax.fill_between(grid / k, lo, hi, step="post", color=_mcol(m), alpha=0.12, lw=0, zorder=2)
            zs = gc[(gc.method == methods[0]) & (gc.model == "zero-shot")]
            n_pt = zs.groupby("split").pid.nunique().mean()
            n_ev = zs.drop_duplicates(["split", "pid"]).groupby("split").event.sum().mean()
            ax.set_title(rs.short(c), loc="left", fontsize=f_lab, fontweight="bold", pad=5)
            ax.set_title(f"n = {n_pt:.0f} · {n_ev:.0f} events", loc="right", fontsize=f_ann, color="0.3", pad=5)
            ax.set_xlim(0, tmax)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=time_unit != "days"))
            ax.grid(axis="y", which="major", color="0.88", lw=0.7, zorder=0)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(axis="y", which="minor", length=2.5)
            if i % ncols == 0:
                ax.set_ylabel("survival gap\n" + r"$S_\mathrm{low}(t) - S_\mathrm{high}(t)$", fontsize=f_tick + 1,
                              linespacing=1.15)
                ax.yaxis.set_tick_params(labelleft=True)
        _dense_yticks(axes[0, 0], f_tick)
        fig.supxlabel(f"time ({time_unit})", fontsize=f_tick + 1, y=0.03 / H, va="bottom")
        hs = [mpl.lines.Line2D([], [], color="k", lw=2.0, marker="o", ms=7, mfc="white", mec="k", mew=1.4,
                               label="zero-shot")]
        hs += [mpl.lines.Line2D([], [], color=_mcol(m), ls="--", lw=1.8, marker=_mmk(m), ms=7, mec="k", mew=0.6,
                                label=mname(m)) for m in methods]
        if band and kmm["adapted"] == "pooled":
            hs.append(mpl.patches.Patch(color="0.5", alpha=0.25, lw=0, label=f"episodes, {band[0]}–{band[1]}th pct"))
        fig.legend(handles=hs, loc="upper left", ncol=len(hs), frameon=False, fontsize=f_tick, borderaxespad=0,
                   bbox_to_anchor=(0.004, 1 - 0.78 / H), handlelength=3.0, handletextpad=0.5, columnspacing=2.2)
        t0, sub = _km_title_parts(kmm, "survival gap by adaptation method")
        _fig_header(fig, title or t0, sub + "; above the zero-shot line = better separation at time t",
                    f_lab + 1, f_ann)
    return fig


_PASTEL = {"high": "#D67272", "low": "#6495C2"}


def plot_km_risk_groups(km, targets=None, time_unit="years", t_max=None, band=(25, 75), at_risk=True, ncols=None,
                        width=7.2, panel_h=1.65, ci=False, title=None, fs=(9.5, 8.5, 7.5)):
    """Compact, pastel-styled KM risk-group comparison across targets."""
    A, summ, alpha = km["assign"], km["summary"], km.get("alpha", 0.05)
    targets = list(targets or dict.fromkeys(A.cohort))
    f_lab, f_tick, f_ann = fs
    k, n = _KM_TIME[time_unit], len(targets)
    ncols = ncols or min(n, 4)
    nrows = int(np.ceil(n / ncols))

    rows_ar = [("zero-shot", "high"), ("zero-shot", "low"), ("adapted", "high"), ("adapted", "low")]
    ar_h = 0.50 if at_risk else 0.0
    H = (panel_h + ar_h + (0.35 if at_risk else 0.15)) * nrows + 0.65
    rc = {"axes.facecolor": "#FAFBFD", "axes.edgecolor": "#526071", "axes.linewidth": 0.75, "grid.color": "#E6ECF2",
          "text.color": "#2B3440", "xtick.color": "#526071", "ytick.color": "#526071", "font.size": f_tick,
          "axes.labelsize": f_lab - 0.5, "axes.titlesize": f_lab, "xtick.labelsize": f_tick, "ytick.labelsize": f_tick}

    with sns.axes_style("whitegrid", rc):
        fig = plt.figure(figsize=(width, H), facecolor="white", layout="constrained")
        fig.get_layout_engine().set(w_pad=0.04, h_pad=0.04, wspace=0.04, hspace=0.08)
        top_gs, body_gs = fig.add_gridspec(2, 1, height_ratios=[0.52, H - 0.52])
        ax_head = fig.add_subplot(top_gs); ax_head.axis("off")
        grid_gs = body_gs.subgridspec(nrows * (2 if at_risk else 1), ncols,
                                      height_ratios=([panel_h, ar_h] if at_risk else [panel_h]) * nrows)
        axes, ar_axes = [], []
        for i, c in enumerate(targets):
            r, col_idx = divmod(i, ncols)
            ax = fig.add_subplot(grid_gs[r * (2 if at_risk else 1), col_idx])
            axr = fig.add_subplot(grid_gs[r * 2 + 1, col_idx]) if at_risk else None
            axes.append(ax); ar_axes.append(axr)
            sns.despine(ax=ax); ax.grid(axis="x", visible=False); ax.tick_params(length=2.5, width=0.75, pad=2)

            g = A[A.cohort == c]
            tmax = t_max if t_max is not None else g.time.max() / k
            grid = np.linspace(0, tmax * k, 400)
            for model in ("zero-shot", "adapted"):
                gm = g[g.model == model]
                for grp in ("high", "low"):
                    gg = gm[gm.group == grp]
                    if gg.empty: continue
                    col = _PASTEL[grp]
                    t, S = _km_curve(gg.time, gg.event, gg.w)
                    ax.step(np.r_[t, tmax * k] / k, np.r_[S, S[-1]], where="post", color=col, ls=KM_LS[model],
                            lw=1.65 if model == "zero-shot" else 1.4, zorder=3 if model == "zero-shot" else 4)
                    if model == "zero-shot" and gm.split.nunique() == 1:
                        cens = gg[(gg.event == 0) & (gg.time <= tmax * k)]
                        ax.plot(cens.time / k, _step_at(t, S, cens.time.values), "|", color=col, ms=3.5, mew=0.75, zorder=3)
                        if ci:
                            from lifelines import KaplanMeierFitter
                            cdf = KaplanMeierFitter().fit(gg.time, gg.event).confidence_interval_survival_function_
                            ax.fill_between(cdf.index / k, cdf.iloc[:, 0], cdf.iloc[:, 1], step="post", color=col, alpha=0.14, lw=0)
                    if model == "adapted" and band and gg.groupby(["split", "episode"]).ngroups > 1:
                        curves = [_step_at(*_km_curve(ge.time, ge.event), grid) for _, ge in gg.groupby(["split", "episode"])]
                        lo, hi = np.percentile(np.vstack(curves), band, axis=0)
                        ax.fill_between(grid / k, lo, hi, step="post", color=col, alpha=0.16, lw=0)

            txt = "\n".join(s for s in (_km_annotation(summ[summ.cohort == c], m, alpha) for m in ("zero-shot", "adapted")) if s)
            ax.text(0.97, 0.96, txt, transform=ax.transAxes, ha="right", va="top", fontsize=f_ann, linespacing=1.25,
                    bbox=dict(fc="#FAFBFD", ec="#DCE3EC", lw=0.45, alpha=0.88, pad=1.4), zorder=6)
            zs = g[g.model == "zero-shot"]
            ax.set_title(f"{rs.short(c)} (n={zs.groupby('split').pid.nunique().mean():.0f}, {zs.groupby('split').event.sum().mean():.0f} ev.)",
                         fontweight="semibold", loc="left", pad=3.5)
            ax.set(xlim=(0, tmax), ylim=(-0.02, 1.03), yticks=[0, 0.25, 0.5, 0.75, 1.0],
                   yticklabels=["0", "0.25", "0.5", "0.75", "1"] if col_idx == 0 else [], xlabel=f"time ({time_unit})")
            if col_idx == 0: ax.set_ylabel("survival", labelpad=2.5)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4 if ncols >= 4 else 5, integer=time_unit != "days"))

            if axr is not None:
                ticks = [x for x in ax.get_xticks() if -1e-9 <= x <= tmax + 1e-9]
                ax.set_xticks(ticks); axr.set_facecolor("white"); axr.grid(False); sns.despine(ax=axr, left=True, bottom=True)
                axr.set(xlim=ax.get_xlim(), ylim=(len(rows_ar) - 0.5, -0.5), xticks=[], yticks=range(len(rows_ar)))
                for j, (model, grp) in enumerate(rows_ar):
                    gg = g[(g.model == model) & (g.group == grp)]
                    for x in ticks:
                        axr.text(x, j, f"{gg.w[gg.time >= x * k].sum():.0f}", ha="center", va="center", fontsize=f_ann, color=_PASTEL[grp])
                axr.set_yticklabels([f"{'ZS' if m == 'zero-shot' else 'AD'} {g_}" for m, g_ in rows_ar] if col_idx == 0 else [], fontsize=f_ann)
                for lab, (_, g_) in zip(axr.get_yticklabels(), rows_ar): lab.set_color(_PASTEL[g_])
                axr.tick_params(axis="y", length=0, pad=3.5)
                if col_idx == 0: axr.set_title("at risk", fontsize=f_ann, loc="left", color="#526071", style="italic", pad=1.5, x=-0.01, ha="right")

        mod, st = km["rep"].split("_", 1)
        thr = km["threshold"].replace("_", " ") if isinstance(km["threshold"], str) else f"cut-off {km['threshold']}"
        q_str = "" if km["q"] == 0.5 else f", q = {km['q']}"
        sp_str = "all splits" if km["split"] == "all" else f"split {km['split']}"
        ax_head.text(0, 0.98, title or f"{MOD_LABEL.get(mod, mod)} · {st}: high vs low predicted risk ({thr}{q_str}; {sp_str})",
                     transform=ax_head.transAxes, ha="left", va="top", fontsize=f_lab + 0.5, fontweight="semibold")        
        hs = [mpl.lines.Line2D([], [], color=_PASTEL[g_], lw=1.8, label=KM_GLAB[g_]) for g_ in ("high", "low")] + [
              mpl.lines.Line2D([], [], color="#526071", ls=KM_LS["zero-shot"], lw=1.65, label="zero-shot (ZS)"),
              mpl.lines.Line2D([], [], color="#526071", ls=KM_LS["adapted"], lw=1.4, label=f"adapted, {km['method']} (AD)")]
        if band and km["adapted"] == "pooled": hs.append(mpl.patches.Patch(color="#94A3B8", alpha=0.32, lw=0, label=f"AD {band[0]}–{band[1]}th pct"))
        ax_head.legend(handles=hs, loc="lower left", bbox_to_anchor=(0, 0), ncol=len(hs), frameon=False, fontsize=f_tick, handlelength=1.7, columnspacing=1.0, handletextpad=0.4, borderaxespad=0)

    fig.km_axes, fig.km_at_risk_axes = axes, ar_axes
    return fig