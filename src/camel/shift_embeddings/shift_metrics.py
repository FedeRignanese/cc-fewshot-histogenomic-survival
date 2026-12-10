"""
Domain-shift and transferability diagnostics on an M-dict (shift_embeddings.to_M).

Covariate shift   : domain_auc, mmd_rbf, frechet, covariate_matrices, ks_summary
Concept shift     : transfer_matrix, signature_corr, prognostic_alignment
Strategy-level    : fewshot_probe (linear analogue of DL vs pretrain+adapt under the evaluation protocol),
                    donor_composition (are the target's nearest source cohorts under-weighted by pooled
                    training?), effective_rank, linear_cka
Summary           : shift_summary (one row per target), risk_cindex (the model's own zero-shot C-index)

Survival models here are L2-penalised Cox fits (scikit-survival / statsmodels, Breslow ties) in a low-dimensional PCA space; they are
diagnostics of what is *linearly* available in a representation, not replacements for the trained model.
"""
import warnings

import numpy as np
import pandas as pd
from scipy.linalg import sqrtm
from scipy.spatial.distance import pdist
from scipy.stats import ks_2samp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import NearestNeighbors
import torch
from torchsurv.metrics.cindex import ConcordanceIndex
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.util import Surv
from statsmodels.duration.hazard_regression import PHReg


# ----------------------------------------------------------------------------- survival utilities
def harrell_c(time, event, risk):
    """Harrell's C (higher risk = shorter survival) with torchsurv's ConcordanceIndex — the same call as the
    trainer's _eval_surv_model (float32 risk/time, boolean event), so every C in the analysis is computed
    by one implementation. Rows with a non-finite risk are dropped; NaN if no event is left."""
    t, e, r = np.asarray(time, float), np.asarray(event).astype(bool), np.asarray(risk, float)
    ok = np.isfinite(r)
    if e[ok].sum() == 0:
        return np.nan
    return float(ConcordanceIndex(checks=False)(torch.tensor(r[ok], dtype=torch.float32), torch.tensor(e[ok]),
                                                torch.tensor(t[ok], dtype=torch.float32), instate=False))


def fit_ridge_cox(X, time, event, alpha=1.0, beta0=None):
    """
    L2-penalised Cox fit (Breslow ties): minimises  -loglik + alpha/2 * ||beta - beta0||^2.
      beta0 None / zeros : scikit-survival CoxPHSurvivalAnalysis(alpha)               (learning from scratch)
      beta0 given        : statsmodels PHReg with offset X @ beta0, ridge on the deviation
                           (fit_regularized penalises -loglik/n, hence alpha / n)     (shrink towards a source fit)
    """
    X = np.asarray(X, float)
    t, e = np.asarray(time, float), np.asarray(event, bool)
    b0 = np.zeros(X.shape[1]) if beta0 is None else np.asarray(beta0, float)
    if e.sum() == 0:
        return b0.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            if not b0.any():
                return CoxPHSurvivalAnalysis(alpha=alpha, ties="breslow").fit(X, Surv.from_arrays(e, t)).coef_
            res = PHReg(t, X, status=e.astype(int), offset=X @ b0, ties="breslow").fit_regularized(
                alpha=alpha / len(t), L1_wt=0.0)
            return b0 + np.asarray(res.params)
        except (ValueError, np.linalg.LinAlgError):          # degenerate episode (e.g. separable): keep the prior
            return b0.copy()


def _surv(M, c):
    s = M["surv"][c]
    return s["time"].values.astype(float), s["event"].values.astype(int)


def _space(M, npc):
    """First `npc` pooled-PCA components of every cohort, scaled to unit pooled variance so that the
    ridge penalty acts equally on every component (M['Xz_by'] is already pooled PCA)."""
    sd = np.vstack([M["Xz_by"][c][:, :npc] for c in M["names"]]).std(0) + 1e-12
    return {c: M["Xz_by"][c][:, :npc] / sd for c in M["names"]}


# ----------------------------------------------------------------------------- covariate shift
def domain_auc(Xs, Xt, seed=0):
    """CV AUC of a logistic classifier separating source from target (0.5 = indistinguishable)."""
    X = np.vstack([Xs, Xt]); y = np.r_[np.zeros(len(Xs)), np.ones(len(Xt))]
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    return float(cross_val_score(LogisticRegression(max_iter=2000), X, y, cv=cv, scoring="roc_auc").mean())


def mmd_rbf(X, Y, gamma=None, max_n=1500, seed=0):
    """Unbiased RBF-MMD^2 (median-heuristic bandwidth); subsamples to max_n per side."""
    rng = np.random.default_rng(seed)
    X = X[rng.choice(len(X), min(len(X), max_n), replace=False)]
    Y = Y[rng.choice(len(Y), min(len(Y), max_n), replace=False)]
    if gamma is None:
        med = np.median(pdist(np.vstack([X, Y])[:500]))
        gamma = 1.0 / (2 * med ** 2 + 1e-12)
    Kxx, Kyy, Kxy = rbf_kernel(X, X, gamma), rbf_kernel(Y, Y, gamma), rbf_kernel(X, Y, gamma)
    m, n = len(X), len(Y)
    return float((Kxx.sum() - np.trace(Kxx)) / (m * (m - 1)) + (Kyy.sum() - np.trace(Kyy)) / (n * (n - 1))
                 - 2 * Kxy.mean())


def frechet(X, Y):
    mu1, mu2 = X.mean(0), Y.mean(0)
    c1, c2 = np.atleast_2d(np.cov(X, rowvar=False)), np.atleast_2d(np.cov(Y, rowvar=False))
    cm = sqrtm(c1 @ c2)
    cm = cm.real if np.iscomplexobj(cm) else cm
    return float(((mu1 - mu2) ** 2).sum() + np.trace(c1 + c2 - 2 * cm))


def covariate_matrices(M, targets=None):
    """source x target matrices of domain AUC, MMD and Fréchet (as in the WSI notebook)."""
    targets = targets or M["targets"]
    names = M["names"]
    out = {k: pd.DataFrame(np.nan, index=names, columns=targets) for k in ("auc", "mmd", "frechet")}
    for tgt in targets:
        Xt = M["Xz_by"][tgt]
        for src in names:
            if src == tgt:
                continue
            Xs = M["Xz_by"][src]
            out["auc"].loc[src, tgt] = domain_auc(Xs, Xt)
            out["mmd"].loc[src, tgt] = mmd_rbf(Xs, Xt)
            out["frechet"].loc[src, tgt] = frechet(Xs, Xt)
    return out


def ks_summary(M, targets=None, use="full_by", pool="sources"):
    """Per-feature KS (source pool vs target), BH-FDR; one row per target."""
    from statsmodels.stats.multitest import multipletests
    targets = targets or M["targets"]
    rows = []
    for tgt in targets:
        srcs = M["source_names"] if pool == "sources" else [c for c in M["names"] if c != tgt]
        P = np.vstack([M[use][c] for c in srcs]); T = M[use][tgt]
        res = [ks_2samp(P[:, j], T[:, j]) for j in range(P.shape[1])]
        ks = np.array([r.statistic for r in res]); p = np.array([r.pvalue for r in res])
        rej = multipletests(p, alpha=0.05, method="fdr_bh")[0]
        rows.append(dict(target=tgt, mean_ks=ks.mean(), p90_ks=np.percentile(ks, 90), max_ks=ks.max(),
                         prop_sig_fdr=rej.mean(), n_features=len(ks)))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- concept shift
def transfer_matrix(M, npc=16, alpha=1.0, diagonal="cv", k=5, seed=0):
    """
    C-index of a ridge-Cox trained on the row cohort and evaluated on the column cohort (shared PCA).
    diagonal="cv": k-fold cross-validated within-cohort C-index (honest ceiling); "insample": as before.
    """
    Z = _space(M, npc)
    nm = M["names"]
    mat = pd.DataFrame(np.nan, index=nm, columns=nm)
    betas = {}
    for tr in nm:
        t, e = _surv(M, tr)
        betas[tr] = fit_ridge_cox(Z[tr], t, e, alpha)
        for te in nm:
            if te != tr:
                tt, ee = _surv(M, te)
                mat.loc[tr, te] = harrell_c(tt, ee, Z[te] @ betas[tr])
        mat.loc[tr, tr] = (cv_cindex(Z[tr], t, e, alpha, k, seed) if diagonal == "cv"
                           else harrell_c(t, e, Z[tr] @ betas[tr]))
    return mat


def cv_cindex(X, t, e, alpha=1.0, k=5, seed=0):
    """Event-stratified k-fold CV C-index of a ridge-Cox (pooled out-of-fold risks)."""
    k = int(min(k, e.sum(), (1 - e).sum())) if e.sum() > 1 else 0
    if k < 2:
        return np.nan
    risk = np.full(len(t), np.nan)
    for tr, te in StratifiedKFold(k, shuffle=True, random_state=seed).split(X, e):
        risk[te] = X[te] @ fit_ridge_cox(X[tr], t[tr], e[tr], alpha)
    return harrell_c(t, e, risk)


def signature_corr(M, npc=16, alpha=1.0):
    """Correlation between per-cohort Cox coefficient vectors (shared PCA): +1 = same prognostic direction."""
    Z = _space(M, npc)
    betas = {c: fit_ridge_cox(Z[c], *_surv(M, c), alpha) for c in M["names"]}
    return pd.DataFrame(betas).corr()


def prognostic_alignment(M, target, npc=16, alpha=1.0, B=200, seed=0):
    """
    Cosine between the pooled-source Cox direction and the target's own Cox direction, with a bootstrap CI
    over target patients, plus per-source cosines (negative = sign-flipped / conflicting source).
    """
    Z = _space(M, npc)
    srcs = M["source_names"]
    Xs = np.vstack([Z[c] for c in srcs])
    ts = np.concatenate([_surv(M, c)[0] for c in srcs]); es = np.concatenate([_surv(M, c)[1] for c in srcs])
    b_pool = fit_ridge_cox(Xs, ts, es, alpha)
    t, e = _surv(M, target)
    b_t = fit_ridge_cox(Z[target], t, e, alpha)
    cos = lambda a, b: float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(B):
        i = rng.integers(0, len(t), len(t))
        boot.append(cos(b_pool, fit_ridge_cox(Z[target][i], t[i], e[i], alpha)))
    per_src = {c: cos(fit_ridge_cox(Z[c], *_surv(M, c), alpha), b_t) for c in srcs}
    n_src = {c: len(Z[c]) for c in srcs}
    conflict = sum(n_src[c] for c in srcs if per_src[c] < 0) / sum(n_src.values())
    return dict(cos_pool_target=cos(b_pool, b_t), cos_lo=float(np.percentile(boot, 2.5)),
                cos_hi=float(np.percentile(boot, 97.5)), conflict_share=conflict, per_source=per_src)


def calibration_slope(M, target, npc=16, alpha=1.0):
    """
    Transportability of the pooled-source Cox rule to `target`, as in the external validation of Cox models
    (van Houwelingen 2000, Stat Med 19:3401; Royston & Altman 2013, BMC Med Res Methodol 13:33; Debray et al.
    2015, J Clin Epidemiol 68:279):
      calibration slope  gamma from h(t | x) = h0(t) exp(gamma * LP_src(x)) fitted in the target (whole cohort),
                         LP_src = Z_target @ beta_src (beta_src = ridge Cox on all pooled sources, as in
                         prognostic_alignment). gamma = 1: the source rule transfers with its scale; 0 < gamma < 1:
                         right direction, attenuated; ~0: no information; < 0: reversed. Wald 95 % CI and p (H0: 0).
      revision test      likelihood-ratio test of the target's own unpenalised Cox on the npc components against
                         the recalibrated source rule (npc - 1 df): small p = target-specific prognostic structure
                         beyond rescaling the source rule (concept shift).
    Unpenalised fits by statsmodels PHReg (Breslow ties); NaN if a fit fails (e.g. too few events).
    """
    from scipy.stats import chi2
    Z = _space(M, npc)
    srcs = M["source_names"]
    Xs = np.vstack([Z[c] for c in srcs])
    ts = np.concatenate([_surv(M, c)[0] for c in srcs]); es = np.concatenate([_surv(M, c)[1] for c in srcs])
    lp = Z[target] @ fit_ridge_cox(Xs, ts, es, alpha)
    t, e = _surv(M, target)
    out = dict(cal_slope=np.nan, cal_slope_lo=np.nan, cal_slope_hi=np.nan, cal_slope_p=np.nan, revision_lr=np.nan, revision_p=np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            f1 = PHReg(t, lp[:, None], status=e.astype(int), ties="breslow").fit()
            g, se = float(f1.params[0]), float(f1.bse[0])
            out.update(cal_slope=g, cal_slope_lo=g - 1.96 * se, cal_slope_hi=g + 1.96 * se, cal_slope_p=float(f1.pvalues[0]))
            ff = PHReg(t, Z[target], status=e.astype(int), ties="breslow").fit()
            lr = max(0.0, 2 * (ff.llf - f1.llf)); df = Z[target].shape[1] - 1
            out.update(revision_lr=lr, revision_p=float(chi2.sf(lr, df)))
        except (ValueError, np.linalg.LinAlgError):
            pass
    return out


# ----------------------------------------------------------------------------- protocol-matched probe
def target_splits(M, target, n_reps=5, test_ratio=0.2, seed=333):
    """Event-stratified train/test splits of the target (split r uses seed+r), as patient indices."""
    _, e = _surv(M, target)
    out = []
    for r in range(n_reps):
        rng = np.random.default_rng(seed + r)
        test = []
        for v in (0, 1):
            idx = np.flatnonzero(e == v)
            test.extend(rng.choice(idx, int(round(test_ratio * len(idx))), replace=False))
        test = np.sort(test)
        out.append((np.setdiff1d(np.arange(len(e)), test), test))
    return out


def ids_to_splits(M, target, protocol):
    """
    Convert trainer splits given as patient ids into row indices of M for `target`.
    protocol: list over repetitions of (train_ids, test_ids, [episode_ids, ...]), e.g. from
              results_story.trainer_protocol (ReptileTrainer._split_target / _sample_target_episodes).
    Patients absent from the representation are dropped. Returns [(train_idx, test_idx, [episode_idx, ...]), ...].
    """
    pos = {p: i for i, p in enumerate(M["ids"][target])}
    idx = lambda ids: np.array(sorted(pos[p] for p in ids if p in pos), dtype=int)
    return [(idx(tr), idx(te), [idx(ep) for ep in eps]) for tr, te, eps in protocol]


def _episode(train_idx, e, size, rho, rng):
    ev, ce = train_idx[e[train_idx] == 1], train_idx[e[train_idx] == 0]
    n_ev = min(len(ev), max(1, int(round(rho * size))))
    n_ce = min(len(ce), size - n_ev)
    return np.r_[rng.choice(ev, n_ev, replace=False), rng.choice(ce, n_ce, replace=False)]


def fewshot_probe(M, target, n_reps=5, n_episodes=25, episode_size=20, rho=0.3, test_ratio=0.2,
                  npc=8, alpha=1.0, alpha_episode=5.0, seed=333, splits=None):
    """
    Linear analogue of the target evaluation protocol in this representation (per split r):
      zero_shot   : Cox fitted on the pooled sources, scored on the target test split
      few_scratch : Cox fitted on one target episode only (prior 0)          ~ DL
      few_prior   : Cox on the episode, shrunk toward the source fit         ~ pretrain + adapt
      full_target : Cox on the whole target training split                   ~ in-domain ceiling
    alpha: penalty for the source / full-target fits; alpha_episode: penalty for the 20-patient episode fits
    (the same for scratch and prior, so the only difference is the centre of the penalty: 0 vs the source fit).
    splits: optional [(train_idx, test_idx, [episode_idx, ...]), ...] (see ids_to_splits) -> use exactly these
            splits and episodes (the trainer's); otherwise splits / episodes are drawn here (target_splits, _episode).
    Returns one row per split (episode results averaged), plus gains.
    """
    Z = _space(M, npc)
    srcs = M["source_names"]
    Xs = np.vstack([Z[c] for c in srcs])
    ts = np.concatenate([_surv(M, c)[0] for c in srcs]); es = np.concatenate([_surv(M, c)[1] for c in srcs])
    b_src = fit_ridge_cox(Xs, ts, es, alpha)
    X = Z[target]; t, e = _surv(M, target)
    if splits is None:                                    # self-drawn splits and episodes
        drawn = []
        for r, (tr, te) in enumerate(target_splits(M, target, n_reps, test_ratio, seed)):
            rng = np.random.default_rng(seed + 10_000 + r)
            drawn.append((tr, te, [_episode(tr, e, episode_size, rho, rng) for _ in range(n_episodes)]))
        splits = drawn
    rows = []
    for r, (tr, te, episodes) in enumerate(splits):
        c = lambda b: harrell_c(t[te], e[te], X[te] @ b)
        scratch, prior = [], []
        for ep in episodes:
            scratch.append(c(fit_ridge_cox(X[ep], t[ep], e[ep], alpha_episode)))
            prior.append(c(fit_ridge_cox(X[ep], t[ep], e[ep], alpha_episode, beta0=b_src)))
        rows.append(dict(target=target, split=r, zero_shot=c(b_src), few_scratch=np.nanmean(scratch),
                         few_prior=np.nanmean(prior), full_target=c(fit_ridge_cox(X[tr], t[tr], e[tr], alpha)),
                         n_test=len(te), events_test=int(e[te].sum())))
    df = pd.DataFrame(rows)
    df["prior_gain"] = df["few_prior"] - df["few_scratch"]      # value of source knowledge at few-shot
    df["adapt_gain"] = df["few_prior"] - df["zero_shot"]        # value of adapting the source fit
    return df


def risk_cindex(M_risk, target, n_reps=5, test_ratio=0.2, seed=333, splits=None):
    """
    The model's own zero-shot C-index (layer 'risk') on the whole target and on the protocol test splits.
    splits: optional [(train_idx, test_idx, ...), ...] (see ids_to_splits); default: target_splits.
    """
    t, e = _surv(M_risk, target)
    r = M_risk["raw"][target][:, 0]
    tests = [sp[1] for sp in splits] if splits is not None else [te for _, te in target_splits(M_risk, target, n_reps, test_ratio, seed)]
    per = [harrell_c(t[te], e[te], r[te]) for te in tests]
    return dict(target=target, risk_c_all=harrell_c(t, e, r), risk_c_splits=float(np.mean(per)),
                risk_c_splits_sd=float(np.std(per, ddof=1)) if len(per) > 1 else np.nan)


# ----------------------------------------------------------------------------- geometry
def effective_rank(X):
    """exp(entropy of normalised singular values) of the centred matrix (Roy & Vetterli 2007)."""
    s = np.linalg.svd(np.asarray(X, float) - np.mean(X, 0), compute_uv=False)
    p = s / s.sum() if s.sum() > 0 else s
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def linear_cka(X, Y):
    """
    Linear CKA (Kornblith et al. 2019) between two representations of the SAME samples (rows aligned).
    Uses the n x n Gram form when features outnumber samples (identical value, no d x d matrices).
    """
    X = np.asarray(X, float) - np.mean(X, 0); Y = np.asarray(Y, float) - np.mean(Y, 0)
    if max(X.shape[1], Y.shape[1]) > X.shape[0]:
        K, L = X @ X.T, Y @ Y.T
        return float((K * L).sum() / (np.linalg.norm(K) * np.linalg.norm(L) + 1e-12))
    hsic = np.linalg.norm(X.T @ Y, "fro") ** 2
    return float(hsic / (np.linalg.norm(X.T @ X, "fro") * np.linalg.norm(Y.T @ Y, "fro") + 1e-12))


def cka_between(Ms, cohort, use="full_by"):
    """CKA matrix between representations (dict name -> M) on the patients of `cohort` they share."""
    names = list(Ms)
    ids = set.intersection(*[set(Ms[n]["ids"][cohort]) for n in names if cohort in Ms[n]["ids"]])
    mats = {}
    for n in names:
        if cohort not in Ms[n]["ids"]:
            continue
        pos = {p: i for i, p in enumerate(Ms[n]["ids"][cohort])}
        sel = [pos[p] for p in sorted(ids)]
        mats[n] = Ms[n][use][cohort][sel]
    keys = list(mats)
    out = pd.DataFrame(np.nan, index=keys, columns=keys)
    for a in keys:
        for b in keys:
            out.loc[a, b] = linear_cka(mats[a], mats[b])
    return out, len(ids)


def donor_composition(M, target, k=10):
    """
    For each target patient, the cohorts of its k nearest SOURCE patients (pooled-PCA space).
    Returns fractions per source cohort and:
      coverage      : median distance target->k-th source neighbour / target->k-th target neighbour
                      (~1: target lies inside the source support; >>1: outside it)
      w_pooled      : training weight the pooled objective (PFL, MeL-MIX) puts on those donors (∝ cohort size)
      w_balanced    : same under cohort-balanced sampling (MeL-BC, 1/S each)
      balance_ratio : w_balanced / w_pooled  (>1: the target's donors are small cohorts that pooled
                      training under-weights -> cohort-balanced meta-learning should help)
    """
    srcs = M["source_names"]
    Xs = np.vstack([M["Xz_by"][c] for c in srcs])
    lab = np.concatenate([[c] * len(M["Xz_by"][c]) for c in srcs])
    Xt = M["Xz_by"][target]
    d_s, i_s = NearestNeighbors(n_neighbors=k).fit(Xs).kneighbors(Xt)
    d_t, _ = NearestNeighbors(n_neighbors=min(k + 1, len(Xt))).fit(Xt).kneighbors(Xt)
    frac = pd.Series(lab[i_s].ravel()).value_counts(normalize=True).reindex(srcs, fill_value=0.0)
    n = pd.Series({c: len(M["Xz_by"][c]) for c in srcs})
    p_pool = n / n.sum()
    w_pool, w_bal = float((frac * p_pool).sum()), float(frac.sum() / len(srcs))
    return dict(fractions=frac, top_donor=frac.idxmax(), top_donor_frac=float(frac.max()),
                coverage=float(np.median(d_s[:, -1]) / (np.median(d_t[:, -1]) + 1e-12)),
                w_pooled=w_pool, w_balanced=w_bal, balance_ratio=w_bal / w_pool)


# ----------------------------------------------------------------------------- summary
def shift_summary(M, targets=None, npc=16, probe_kw=None, k_donor=10, M_risk=None, protocol=None):
    """
    One row per target with covariate shift (source pool vs target), concept shift, geometry,
    donors and the protocol-matched linear probe. M_risk: optional M of layer 'risk' of the same model.
    protocol: optional {target: [(train_ids, test_ids, [episode_ids, ...]), ...]} of patient ids (the trainer's
              splits and episodes); used by the probe and by the model zero-shot C instead of self-drawn splits.
    """
    targets = targets or M["targets"]
    probe_kw = dict(probe_kw or {})
    srcs = M["source_names"]
    pool = np.vstack([M["Xz_by"][c] for c in srcs])
    rows = []
    for tgt in targets:
        Xt = M["Xz_by"][tgt]; t, e = _surv(M, tgt)
        al = prognostic_alignment(M, tgt, npc=npc)
        cs = calibration_slope(M, tgt, npc=npc)
        dn = donor_composition(M, tgt, k=k_donor)
        sp = ids_to_splits(M, tgt, protocol[tgt]) if protocol is not None else None
        pr = fewshot_probe(M, tgt, splits=sp, **probe_kw).mean(numeric_only=True)
        row = dict(target=tgt, n=len(t), event_rate=float(e.mean()),
                   domain_auc=domain_auc(pool, Xt), mmd=mmd_rbf(pool, Xt), frechet=frechet(pool, Xt),
                   eff_rank_target=effective_rank(M["full_by"][tgt]),
                   eff_rank_ratio=effective_rank(M["full_by"][tgt]) / effective_rank(np.vstack([M["full_by"][c] for c in srcs])),
                   # in-domain ceiling = transfer_matrix diagonal: same estimator on the same rescaled 16-PC space (_space)
                   within_cv_c=cv_cindex(_space(M, npc)[tgt], t, e),
                   cos_pool_target=al["cos_pool_target"], cos_lo=al["cos_lo"], cos_hi=al["cos_hi"],
                   conflict_share=al["conflict_share"],
                   **cs,
                   coverage=dn["coverage"], top_donor=dn["top_donor"], top_donor_frac=dn["top_donor_frac"],
                   balance_ratio=dn["balance_ratio"],
                   probe_zero_shot=pr["zero_shot"], probe_few_scratch=pr["few_scratch"],
                   probe_few_prior=pr["few_prior"], probe_full=pr["full_target"],
                   probe_prior_gain=pr["prior_gain"], probe_adapt_gain=pr["adapt_gain"])
        if M_risk is not None and tgt in M_risk["names"]:
            rc = risk_cindex(M_risk, tgt, probe_kw.get("n_reps", 5), probe_kw.get("test_ratio", 0.2),
                             probe_kw.get("seed", 333),
                             splits=ids_to_splits(M_risk, tgt, protocol[tgt]) if protocol is not None else None)
            row.update(model_zero_shot=rc["risk_c_splits"], model_zero_shot_all=rc["risk_c_all"])
        rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- link to performance
def strategy_gaps(perf, value="cindex_mean", model_col="model", strategy_col="training", cohort_col="cohort_test"):
    """
    perf: results table with one row per (model, cohort, strategy[, adaptation]) — e.g. collect_adapt_res()
    filtered to one adaptation method, or the legacy res_explorer_2 table. Returns per (model, cohort):
    C-index per strategy and the gaps PFL-DL, MeL-DL, MeL-PFL.
    """
    wide = perf.pivot_table(index=[model_col, cohort_col], columns=strategy_col, values=value, aggfunc="mean")
    wide.columns = [str(c) for c in wide.columns]
    pairs = {"PFL_minus_DL": ("pretrain", "direct"), "MeL_minus_DL": ("meta", "direct"),
             "MeL_minus_PFL": ("meta", "pretrain")}
    for k, (a, b) in pairs.items():
        if a in wide and b in wide:
            wide[k] = wide[a] - wide[b]
    return wide.reset_index().rename(columns={cohort_col: "target"})


def spearman_table(df, x_cols, y_cols):
    """Spearman rho (and n) between shift metrics and performance gaps; descriptive (few targets)."""
    from scipy.stats import spearmanr
    rows = []
    for y in y_cols:
        for x in x_cols:
            d = df[[x, y]].dropna()
            if len(d) >= 4:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    rho, p = spearmanr(d[x], d[y])
                rows.append(dict(gap=y, metric=x, rho=rho, p=p, n=len(d)))
    return pd.DataFrame(rows)
