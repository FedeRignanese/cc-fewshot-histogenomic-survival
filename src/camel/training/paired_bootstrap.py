"""
Paired bootstrap confidence intervals for the adaptation gain  Δ = C_adapted − C_base.

Base and adapted models are evaluated on the SAME test rows, so the comparison is paired: each bootstrap
resample of test patients is applied to both models, and Δ is recomputed on that resample. The variance
that the two models share (which patients happen to be in the test set) cancels, giving a tighter and
correct interval compared with treating the two C-indices as independent.

Design choices
--------------
* Resampling unit = PATIENT (cluster bootstrap). A patient's slides stay together, because slides of the
  same patient share time/event and are not independent.
* C-index = torchsurv's ConcordanceIndex (Harrell), called exactly as in the trainer's _eval_surv_model
  (float32 risk/time, boolean event), so the point estimates equal `test_metric_*` and every resample uses
  the same library. A bootstrap resample is passed to torchsurv as explicit rows: each test row is repeated
  as many times as its patient was drawn (copies of one patient share time, so they are never compared).
  torchsurv's own compare(method="bootstrap") is not used: it resamples the pooled rows of the two models
  under H0 (unpaired, one-sided, slide-level), whereas Δ needs a paired, patient-level resample.
* Several repetitions (different 80/20 splits of the same cohort) are resampled JOINTLY: one multinomial
  draw of counts over the union of their test patients is applied to every repetition. This keeps the
  correlation between overlapping test sets, so the CI of the grand mean over repetitions is valid. With a
  single repetition it reduces exactly to the ordinary patient bootstrap of the test set.
* Two intervals for the mean gain over episodes:
    - "patients":            episodes fixed, test patients resampled → uncertainty of THIS set of episodes;
    - "patients+episodes":   episodes also resampled with replacement → uncertainty of the expected gain
                             of a random 20-patient episode (usually wider: it adds the episode-to-episode
                             spread; with finite B the percentile interval can be slightly narrower).
* Absolute C of the base and adapted models is reported from the SAME resamples (marginal percentile intervals of
  C_base* and C_adapted*): no extra C-index calls, and the absolute and Δ intervals describe the same draws.
* Two evaluation levels: "slide" (one row per slide, as the trainer's test_metric) and "patient"
  (mean predicted log-risk over each patient's slides, one row per patient).
* Integrated Brier score (IBS, IPCW, torchsurv; lower = better) on the SAME resamples as the C-index, when the
  predictions carry the calibration rows of every episode (rep["calib"], written by the trainer since IBS
  bootstrapping was added). A Cox head outputs only a relative risk, so each model's baseline survival is the Breslow
  estimate on the adaptation EPISODE (the only target labels a few-shot method may use), computed with that model's
  own risks: the adapted model on its episode, and the zero-shot model on the SAME episode, so the two differ only
  in their risk scores. ΔIBS = IBS_adapted − IBS_base (< 0: adaptation improves the predicted survival curves).
  Per resample, the episode baselines and the time grid (n_times points between the q-quantiles of the test
  follow-up, as the trainer) stay fixed, and the IPCW weights are re-estimated on the resampled test patients.
  The zero-shot IBS therefore depends on the episode: base values are (R, E), not (R,).

Cost: B × (1 + n_episodes) × n_reps torchsurv calls per level (≈ 1–5 ms each for 50–250 rows): with B = 1000,
25 episodes and both levels, about 2–3 min for 1 repetition and about 12 min for 5. The IBS adds, per resample and
repetition, two Kaplan-Meier fits (IPCW weights) and one vectorised Brier computation for all 2 x n_episodes models.
"""
from __future__ import annotations

import numpy as np
import torch
from torchsurv.loss.cox import baseline_survival_function, survival_function_cox
from torchsurv.metrics.brier_score import BrierScore
from torchsurv.metrics.cindex import ConcordanceIndex
from torchsurv.stats.ipcw import get_ipcw

IBS_TIMES, IBS_Q = 50, (0.1, 0.8)        # time grid of the IBS: IBS_TIMES points between the IBS_Q quantiles of test follow-up


def cindex(risk, event, time):
    """Harrell's C with torchsurv's ConcordanceIndex, called as in the trainer (float32 risk/time, bool event).
    NaN if the rows contain no comparable pair (e.g. a resample without events)."""
    try:
        return float(ConcordanceIndex(checks=False)(torch.as_tensor(np.asarray(risk), dtype=torch.float32),
                                                    torch.as_tensor(np.asarray(event)).bool(),
                                                    torch.as_tensor(np.asarray(time), dtype=torch.float32), instate=False))
    except ValueError:            # "No comparable pairs, denominator is 0."
        return np.nan


def _patient_level(pids, risk, event, time):
    """Slide rows → one row per patient (mean log-risk; time/event are patient-level already)."""
    pids = np.asarray(pids).astype(str)
    uniq, inv = np.unique(pids, return_inverse=True)
    n = len(uniq)
    cnt = np.bincount(inv, minlength=n)
    r = np.asarray(risk, dtype=np.float64)
    r_pt = np.bincount(inv, weights=r, minlength=n) / cnt
    first = np.zeros(n, dtype=int)
    first[inv[::-1]] = np.arange(len(pids))[::-1]           # first row of each patient
    return uniq, r_pt, np.asarray(event)[first], np.asarray(time)[first]


# ----------------------------------------------------------------------------------------------------------------
# Integrated Brier score (same computation as ReptileTrainer._ibs, which calls ibs())
# ----------------------------------------------------------------------------------------------------------------
def _t(x, dtype=torch.float32):
    """numpy / list / tensor -> CPU tensor (float32 risks and times, bool events, as in the trainer)."""
    return torch.as_tensor(np.asarray(x.cpu() if torch.is_tensor(x) else x), dtype=dtype)


def ibs_grid(time, n_times: int = IBS_TIMES, q=IBS_Q) -> torch.Tensor:
    """Time grid of the IBS: n_times points between the q-quantiles of the TEST follow-up times."""
    return torch.linspace(*torch.quantile(_t(time), torch.tensor(q)).tolist(), n_times)


def survival_curves(risk, c_risk, c_event, c_time, new_time) -> torch.Tensor:
    """Cox survival curves S_i(t) = S0(t) ** exp(risk_i) of the rows `risk` on `new_time`, with the Breslow baseline
    S0 estimated on the calibration rows (c_risk, c_event, c_time) of the same model. Returns (n, len(new_time))."""
    s0 = baseline_survival_function(_t(c_risk), _t(c_event, torch.bool), _t(c_time))
    return survival_function_cox(s0, _t(risk), _t(new_time))


def ibs(risk, event, time, c_risk, c_event, c_time, n_times: int = IBS_TIMES, q=IBS_Q) -> float:
    """Integrated Brier score with IPCW (torchsurv) of one model on the test rows (risk, event, time).
    Baseline survival: Breslow on the calibration rows (c_*: the adaptation episode, the model's own risks); grid:
    ibs_grid(time); censoring weights from the Kaplan-Meier of the test censoring times. Lower is better.
    This is the function behind ReptileTrainer._ibs (trainer values and bootstrap point estimates are identical)."""
    new_time = ibs_grid(time, n_times, q)
    ev, tm = _t(event, torch.bool), _t(time)
    bs = BrierScore()
    bs(survival_curves(risk, c_risk, c_event, c_time, new_time), ev, tm, new_time=new_time,
       weight=get_ipcw(ev, tm), weight_new_time=get_ipcw(ev, tm, new_time))
    return float(bs.integral())


def _ibs_many(S, ev, tm, new_time) -> np.ndarray:
    """IBS of M models at once on the same test rows: S (M, n, T) survival curves, ev (n,) bool, tm (n,) float32.
    The same formula as torchsurv BrierScore (IPCW from the KM of these rows' censoring) + BrierScore.integral(),
    vectorised over models. Used on every bootstrap resample; NaN if the weights cannot be estimated."""
    try:
        w, w_new = get_ipcw(ev, tm), get_ipcw(ev, tm, new_time)
    except (ValueError, RuntimeError):
        return np.full(S.shape[0], np.nan)
    case = ((tm[:, None] <= new_time[None, :]) & ev[:, None]).int()            # (n, T) event before t
    ctrl = (tm[:, None] > new_time[None, :]).int()                              # (n, T) still at risk at t
    res = torch.square(S) * case * w[:, None] + torch.square(1.0 - S) * ctrl * w_new[None, :]
    bs = res.mean(dim=1)                                                        # (M, T) Brier score curves
    return (torch.trapezoid(bs, new_time, dim=1) / (new_time[-1] - new_time[0])).numpy().astype(np.float64)


def _calib_rows(cal, which, level):
    """Calibration rows (risk, event, time) of one episode for 'base' or 'adapted' at `level`."""
    pids = np.asarray(cal["pids"]).astype(str)
    if level == "patient":
        _, r, ev, tm = _patient_level(pids, cal[which], cal["event"], cal["time"])
    else:
        r, ev, tm = np.asarray(cal[which], dtype=np.float64), cal["event"], cal["time"]
    return r, np.asarray(ev).astype(bool), np.asarray(tm, dtype=np.float64)


def has_calibration(reps) -> bool:
    """True if every repetition carries the episode calibration rows needed for the IBS (rep['calib'])."""
    return all(isinstance(r.get("calib"), (list, tuple)) and len(r["calib"]) == np.atleast_2d(r["adapted"]).shape[0]
               for r in reps)


def _boot_p(d):
    """Two-sided percentile-bootstrap p-value for H0: Δ = 0 (resolution 2/B)."""
    d = d[np.isfinite(d)]
    return float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))


def paired_bootstrap_adaptation(reps, n_boot: int = 1000, alpha: float = 0.05, seed: int = 0,
                                levels=("slide", "patient"), return_replicates: bool = False, with_ibs=None) -> dict:
    """Paired bootstrap of Δ = C_adapted − C_base for every repetition / episode and for their means.

    Args:
        reps: list (one per repetition) of dicts with keys
              pids    (n,)    patient id of each test row (slide level),
              time    (n,)    follow-up time, event (n,) event indicator,
              base    (n,)    risk of the un-adapted model,
              adapted (E, n)  risk of the model adapted on each of the E episodes,
              all on the SAME rows in the SAME order.
        n_boot: number of bootstrap resamples B (p-value resolution 2/B).
        alpha: 1 − confidence level (percentile interval [alpha/2, 1 − alpha/2]).
        seed: seed of the bootstrap generator (counts and episode resampling).
        levels: evaluation levels to compute ("slide" = trainer metric, "patient" = mean risk per patient).
        return_replicates: also return the per-resample C-indices under key "replicates" (draw_replicates
              output; save it with save_replicates so that later analyses can read instead of recompute).
        with_ibs: IBS on the same resamples (None = when the reps carry rep["calib"]; see draw_replicates).
    Returns:
        dict keyed by level, each with:
          c_base (R,), c_adapted (R, E), delta_episode (R, E), delta_rep (R,), delta (scalar, mean over R),
          ci_episode (R, E, 2), p_episode (R, E),
          ci_rep (R, 2), p_rep (R,), se_rep (R,),
          ci (2,), p, se                       [grand mean over repetitions, patients resampled],
          ci_pe (2,), se_pe                    [grand mean, patients + episodes resampled],
          n_episodes_ci_above0, n_episodes_ci_below0,
          absolute C (same resamples, marginal percentile intervals):
          ci_c_base_rep (R, 2), ci_c_base (2,), se_c_base         [base model; ci_c_base = grand mean over reps],
          ci_c_adapted_episode (R, E, 2), ci_c_adapted_rep (R, 2),
          ci_c_adapted (2,), se_c_adapted                         [mean over episodes, patients resampled],
          ci_c_adapted_pe (2,)                                    [mean over episodes, patients + episodes],
          ibs (only with calibration rows): the same quantities for the IBS (see summarise_ibs), on the same
          resamples, Δ = IBS_adapted − IBS_base (< 0 = better after adaptation),
        plus n_boot, alpha, seed (and replicates if return_replicates).
    """
    raw = draw_replicates(reps, n_boot=n_boot, seed=seed, levels=levels, with_ibs=with_ibs)
    out = summarise_replicates(raw, alpha=alpha)
    if return_replicates:
        out["replicates"] = raw
    return out


def draw_replicates(reps, n_boot: int = 1000, seed: int = 0, levels=("slide", "patient"), with_ibs=None,
                    n_times: int = IBS_TIMES, q=IBS_Q) -> dict:
    """The expensive part of paired_bootstrap_adaptation: the C-index of the base and of every adapted model on
    every paired patient resample (one multinomial draw over the union of the repetitions' test patients, shared
    by all models and repetitions), plus the episode draws of the patients+episodes interval. With the episodes'
    calibration rows (rep["calib"]), also the IBS of the base and adapted models on the SAME resamples.

    Args:
        with_ibs: None -> compute the IBS if every repetition has rep["calib"] (has_calibration); True / False force it.
        n_times, q: IBS time grid (ibs_grid), as ReptileTrainer._ibs.
    Returns:
        dict n_boot, seed, levels, epi_idx (B, R, E), ibs (bool) and, per level, {c_base (R,), c_adapted (R, E),
        cb_star (B, R), ca_star (B, R, E), fingerprint (str: test rows + B + seed, see rows_fingerprint)} and, if ibs,
        {ibs_base (R, E), ibs_adapted (R, E), ib_star (B, R, E), ia_star (B, R, E)}: the zero-shot model's IBS uses
        the Breslow baseline of each episode, so it has one value per episode.
    """
    rng = np.random.default_rng(seed)
    R = len(reps)
    E = np.asarray(reps[0]["adapted"]).shape[0]
    do_ibs = has_calibration(reps) if with_ibs is None else bool(with_ibs)
    if do_ibs and not has_calibration(reps):
        raise ValueError("with_ibs=True but the predictions have no episode calibration rows (rep['calib'])")
    union = np.unique(np.concatenate([np.asarray(r["pids"]).astype(str) for r in reps]))
    # one multinomial draw of patient counts per resample, shared by all repetitions
    counts = rng.multinomial(len(union), np.full(len(union), 1.0 / len(union)), size=n_boot).astype(np.float64)
    epi_idx = rng.integers(0, E, size=(n_boot, R, E))          # episode resampling (patients+episodes CI)

    raw = {"n_boot": int(n_boot), "seed": int(seed), "levels": list(levels), "epi_idx": epi_idx, "ibs": do_ibs}
    for level in levels:
        c_base, c_adapt = np.zeros(R), np.zeros((R, E))
        cb_star, ca_star = np.zeros((n_boot, R)), np.zeros((n_boot, R, E))
        if do_ibs:
            ibs_b, ibs_a = np.zeros((R, E)), np.zeros((R, E))
            ib_star, ia_star = np.zeros((n_boot, R, E)), np.zeros((n_boot, R, E))
        for k, rep in enumerate(reps):
            adapted = np.atleast_2d(np.asarray(rep["adapted"], dtype=np.float64))
            pids, time, event = np.asarray(rep["pids"]).astype(str), rep["time"], rep["event"]
            if level == "patient":
                upid, base_r, ev, tm = _patient_level(pids, rep["base"], event, time)
                ad_r = np.stack([_patient_level(pids, a, event, time)[1] for a in adapted])
                row_pid = upid
            else:
                base_r, ev, tm, ad_r, row_pid = np.asarray(rep["base"], float), event, time, adapted, pids
            w_rows = counts[:, np.searchsorted(union, row_pid)].astype(int)    # (B, n) copies of each row
            ev, tm = np.asarray(ev).astype(bool), np.asarray(tm, dtype=np.float64)
            c_base[k] = cindex(base_r, ev, tm)
            c_adapt[k] = [cindex(a, ev, tm) for a in ad_r]
            if do_ibs:
                # survival curves of every (episode, model) on the full test rows, Breslow baseline on the episode with
                # the model's own risks; row order: episode 0 base, episode 0 adapted, episode 1 base, ...
                grid, ev_t, tm_t = ibs_grid(tm, n_times, q), _t(ev, torch.bool), _t(tm)
                S = []
                for e, cal in enumerate(rep["calib"]):
                    for which, r_test in (("base", base_r), ("adapted", ad_r[e])):
                        S.append(survival_curves(r_test, *_calib_rows(cal, which, level), grid))
                    ibs_b[k, e] = ibs(base_r, ev, tm, *_calib_rows(cal, "base", level), n_times=n_times, q=q)
                    ibs_a[k, e] = ibs(ad_r[e], ev, tm, *_calib_rows(cal, "adapted", level), n_times=n_times, q=q)
                S = torch.stack(S)                                                # (2E, n, T)
            rows = np.arange(len(tm))
            for b in range(n_boot):
                idx = np.repeat(rows, w_rows[b])                                # explicit bootstrap resample
                eb, tb = ev[idx], tm[idx]
                cb_star[b, k] = cindex(base_r[idx], eb, tb)
                ca_star[b, k] = [cindex(a[idx], eb, tb) for a in ad_r]
                if do_ibs:                                                      # same resampled rows as the C-index
                    it = torch.as_tensor(idx)
                    v = _ibs_many(S[:, it, :], ev_t[it], tm_t[it], grid)
                    ib_star[b, k], ia_star[b, k] = v[0::2], v[1::2]
        raw[level] = {"c_base": c_base, "c_adapted": c_adapt, "cb_star": cb_star, "ca_star": ca_star,
                      "fingerprint": rows_fingerprint(reps, level, n_boot, seed)}
        if do_ibs:
            raw[level].update({"ibs_base": ibs_b, "ibs_adapted": ibs_a, "ib_star": ib_star, "ia_star": ia_star})
    return raw


def summarise_replicates(raw: dict, alpha: float = 0.05) -> dict:
    """Intervals, SEs and p-values of paired_bootstrap_adaptation from draw_replicates() output (cheap: no
    C-index call). summarise_replicates(draw_replicates(reps, B, seed)) == paired_bootstrap_adaptation(reps, B, seed)."""
    q = [100 * alpha / 2, 100 * (1 - alpha / 2)]
    epi_idx = raw["epi_idx"]
    out = {"n_boot": raw["n_boot"], "alpha": alpha, "seed": raw["seed"]}
    for level in raw["levels"]:
        L = raw[level]
        c_base, c_adapt, cb_star, ca_star = L["c_base"], L["c_adapted"], L["cb_star"], L["ca_star"]
        R, E = c_adapt.shape
        d_epi, d_epi_star = c_adapt - c_base[:, None], ca_star - cb_star[:, :, None]
        d_rep, d_rep_star = d_epi.mean(1), d_epi_star.mean(2)
        d_pe_star = np.take_along_axis(ca_star, epi_idx, axis=2).mean(2) - cb_star      # (B, R)
        g_star, g_pe_star = d_rep_star.mean(1), d_pe_star.mean(1)
        ci_epi = np.moveaxis(np.nanpercentile(d_epi_star, q, axis=0), 0, -1)               # (R, E, 2)
        res = {
            "c_base": c_base, "c_adapted": c_adapt,
            "delta_episode": d_epi, "delta_rep": d_rep, "delta": float(d_rep.mean()),
            "ci_episode": ci_epi,
            "p_episode": np.array([[_boot_p(d_epi_star[:, k, e]) for e in range(E)] for k in range(R)]),
            "ci_rep": np.nanpercentile(d_rep_star, q, axis=0).T, "se_rep": np.nanstd(d_rep_star, axis=0),
            "p_rep": np.array([_boot_p(d_rep_star[:, k]) for k in range(R)]),
            "ci": np.nanpercentile(g_star, q), "se": float(np.nanstd(g_star)), "p": _boot_p(g_star),
            "ci_pe": np.nanpercentile(g_pe_star, q), "se_pe": float(np.nanstd(g_pe_star)),
            "n_episodes_ci_above0": int((ci_epi[..., 0] > 0).sum()),
            "n_episodes_ci_below0": int((ci_epi[..., 1] < 0).sum()),
        }
        # Absolute C of the base and adapted models, from the SAME resamples as Δ (no extra C-index calls):
        # marginal percentile intervals, so they are consistent with the Δ intervals above.
        cb_g_star = cb_star.mean(1)                                                   # (B,) grand mean over reps
        ca_rep_star = ca_star.mean(2)                                                 # (B, R) mean over episodes
        ca_pe_star = np.take_along_axis(ca_star, epi_idx, axis=2).mean(2)            # (B, R) episodes resampled
        res.update({
            "ci_c_base_rep": np.nanpercentile(cb_star, q, axis=0).T,                 # (R, 2)
            "ci_c_base": np.nanpercentile(cb_g_star, q), "se_c_base": float(np.nanstd(cb_g_star)),
            "ci_c_adapted_episode": np.moveaxis(np.nanpercentile(ca_star, q, axis=0), 0, -1),   # (R, E, 2)
            "ci_c_adapted_rep": np.nanpercentile(ca_rep_star, q, axis=0).T,          # (R, 2)
            "ci_c_adapted": np.nanpercentile(ca_rep_star.mean(1), q),
            "se_c_adapted": float(np.nanstd(ca_rep_star.mean(1))),
            "ci_c_adapted_pe": np.nanpercentile(ca_pe_star.mean(1), q),
            # SE of the adapted C with episodes resampled: SD over resamples of the same quantity as ci_c_adapted_pe
            # (pooled over targets as sqrt(sum SE_t^2) / n_targets by results_story._pool_rows)
            "se_c_adapted_pe": float(np.nanstd(ca_pe_star.mean(1))),
        })
        if "ia_star" in L:
            res["ibs"] = summarise_ibs(L, epi_idx, alpha=alpha)
        out[level] = res
    return out


def summarise_ibs(L: dict, epi_idx, alpha: float = 0.05) -> dict:
    """IBS part of summarise_replicates for one level (L = draw_replicates()[level] with ibs_* / ib_star / ia_star).

    Δ = IBS_adapted − IBS_base per episode (both calibrated on that episode), averaged as for the C-index:
    delta_episode (R, E), delta_rep (R,), delta (grand mean); ci / se / p (patients resampled, episodes fixed),
    ci_pe / se_pe (patients + episodes resampled: the same episode draw is applied to base and adapted),
    ci_rep, se_rep, p_rep, ci_episode, p_episode, n_episodes_ci_below0 (adaptation significantly better) /
    n_episodes_ci_above0 (worse). Absolute IBS from the same resamples: ibs_base, ibs_adapted (R, E);
    ci_ibs_base(_rep, _pe), se_ibs_base; ci_ibs_adapted(_episode, _rep, _pe), se_ibs_adapted, se_ibs_adapted_pe.
    """
    q = [100 * alpha / 2, 100 * (1 - alpha / 2)]
    ib, ia, ib_s, ia_s = L["ibs_base"], L["ibs_adapted"], L["ib_star"], L["ia_star"]
    R, E = ia.shape
    d_epi, d_epi_s = ia - ib, ia_s - ib_s                                          # (R, E), (B, R, E)
    d_rep, d_rep_s = d_epi.mean(1), d_epi_s.mean(2)
    take = lambda x: np.take_along_axis(x, epi_idx, axis=2).mean(2)               # (B, R) episodes resampled
    g_s, g_pe_s = d_rep_s.mean(1), (take(ia_s) - take(ib_s)).mean(1)
    ci_epi = np.moveaxis(np.nanpercentile(d_epi_s, q, axis=0), 0, -1)             # (R, E, 2)
    b_rep_s, a_rep_s = ib_s.mean(2), ia_s.mean(2)                                   # (B, R)
    return {
        "ibs_base": ib, "ibs_adapted": ia,
        "delta_episode": d_epi, "delta_rep": d_rep, "delta": float(d_rep.mean()),
        "ci_episode": ci_epi,
        "p_episode": np.array([[_boot_p(d_epi_s[:, k, e]) for e in range(E)] for k in range(R)]),
        "ci_rep": np.nanpercentile(d_rep_s, q, axis=0).T, "se_rep": np.nanstd(d_rep_s, axis=0),
        "p_rep": np.array([_boot_p(d_rep_s[:, k]) for k in range(R)]),
        "ci": np.nanpercentile(g_s, q), "se": float(np.nanstd(g_s)), "p": _boot_p(g_s),
        "ci_pe": np.nanpercentile(g_pe_s, q), "se_pe": float(np.nanstd(g_pe_s)),
        "n_episodes_ci_above0": int((ci_epi[..., 0] > 0).sum()),
        "n_episodes_ci_below0": int((ci_epi[..., 1] < 0).sum()),
        "ci_ibs_base_rep": np.nanpercentile(b_rep_s, q, axis=0).T,
        "ci_ibs_base": np.nanpercentile(b_rep_s.mean(1), q), "se_ibs_base": float(np.nanstd(b_rep_s.mean(1))),
        "ci_ibs_base_pe": np.nanpercentile(take(ib_s).mean(1), q),
        "ci_ibs_adapted_episode": np.moveaxis(np.nanpercentile(ia_s, q, axis=0), 0, -1),
        "ci_ibs_adapted_rep": np.nanpercentile(a_rep_s, q, axis=0).T,
        "ci_ibs_adapted": np.nanpercentile(a_rep_s.mean(1), q), "se_ibs_adapted": float(np.nanstd(a_rep_s.mean(1))),
        "ci_ibs_adapted_pe": np.nanpercentile(take(ia_s).mean(1), q),
        "se_ibs_adapted_pe": float(np.nanstd(take(ia_s).mean(1))),
    }


# ----------------------------------------------------------------------------------------------------------------
# Per-resample values on disk (results/bootstrap_replicates_B<B>_seed<seed>.npz): computed once per run and
# (B, seed), read by later analyses
# ----------------------------------------------------------------------------------------------------------------
def replicates_filename(n_boot, seed) -> str:
    """Name of the replicate file of one (B, seed) inside a run's results/ folder. Several can coexist, e.g. the
    trainer's (adaptation.bootstrap n_boot / seed) and a backfilled one with the B / seed used by the notebook."""
    return f"bootstrap_replicates_B{int(n_boot)}_seed{int(seed)}.npz"

_REPLICATES_FORMAT = 2        # 2: optional IBS arrays (ibs_base, ibs_adapted, ib_star, ia_star); format-1 files are read too
_IBS_KEYS = ("ibs_base", "ibs_adapted", "ib_star", "ia_star")


def rows_fingerprint(reps, level, n_boot, seed) -> str:
    """Identity of a bootstrap: md5 of the test rows at `level` (patient ids, event, time, in order, for every
    repetition) + B + seed. Two models with equal fingerprints were resampled identically, so their per-resample
    C-indices can be differenced (paired). Stable across processes and machines (unlike Python's hash())."""
    import hashlib
    h = hashlib.md5()
    for rep in reps:
        _, ev, tm, pid = _rows(rep, "base", level)
        h.update("\x00".join(map(str, pid)).encode()); h.update(b"|")
        h.update(np.ascontiguousarray(ev, dtype=np.uint8).tobytes()); h.update(b"|")
        h.update(np.ascontiguousarray(tm, dtype=np.float64).tobytes()); h.update(b"#")
    return f"{h.hexdigest()}|B={int(n_boot)}|seed={int(seed)}"


def save_replicates(path, raw: dict) -> None:
    """Write draw_replicates() output to `path` (.npz, compressed; written to a temporary file then renamed, so a
    reader never sees a half-written file). About 0.5-1 MB for B = 1000, 5 repetitions x 10 episodes, 2 levels
    (about twice that with the IBS arrays)."""
    import os
    arrays = {"format": np.array(_REPLICATES_FORMAT), "n_boot": np.array(raw["n_boot"]), "seed": np.array(raw["seed"]),
              "levels": np.array(raw["levels"]), "epi_idx": np.asarray(raw["epi_idx"], dtype=np.int32),
              "ibs": np.array(bool(raw.get("ibs", False)))}
    for level in raw["levels"]:
        for k in ("c_base", "c_adapted", "cb_star", "ca_star") + (_IBS_KEYS if raw.get("ibs") else ()):
            arrays[f"{level}__{k}"] = np.asarray(raw[level][k], dtype=np.float64)
        arrays[f"{level}__fingerprint"] = np.array(raw[level]["fingerprint"])
    path = str(path)
    tmp = path[:-4] + ".tmp.npz" if path.endswith(".npz") else path + ".tmp.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def load_replicates(path) -> dict:
    """Read a file written by save_replicates() back into the draw_replicates() structure."""
    with np.load(str(path), allow_pickle=False) as z:
        if int(z["format"]) not in (1, _REPLICATES_FORMAT):
            raise ValueError(f"{path}: replicate format {int(z['format'])}, expected 1 or {_REPLICATES_FORMAT}")
        has_ibs = "ibs" in z.files and bool(z["ibs"])
        raw = {"n_boot": int(z["n_boot"]), "seed": int(z["seed"]), "levels": [str(x) for x in z["levels"]],
               "epi_idx": z["epi_idx"].astype(np.int64), "ibs": has_ibs}
        for level in raw["levels"]:
            raw[level] = {k: z[f"{level}__{k}"] for k in ("c_base", "c_adapted", "cb_star", "ca_star")
                          + (_IBS_KEYS if has_ibs else ())}
            raw[level]["fingerprint"] = str(z[f"{level}__fingerprint"])
    return raw


def model_from_replicates(raw: dict, level: str, which: str = "base", metric: str = "c", episodes: str = "fixed") -> dict:
    """One model's bootstrap from stored replicates, in the bootstrap_c() format {c (R,), c_star (B, R), key}, so that
    two runs can be differenced with contrast().
        which   : 'base'    -> the zero-shot model;
                  'adapted' -> the adapted models, averaged over the episodes (as bootstrap_c);
                  'gain'    -> adapted − base (the adaptation gain), averaged over the episodes.
        metric  : 'c' (C-index) or 'ibs' (integrated Brier score; needs replicates with IBS: raw['ibs']; the zero-shot
                  IBS is averaged over the episodes whose Breslow baseline it uses).
        episodes: 'fixed'     -> mean over the run's own episodes (interval for THIS set of episodes);
                  'resampled' -> on resample b the episodes are also drawn with replacement (raw['epi_idx'][b]), as for
                                 ci_pe: interval for the expected value over random episodes. The draws depend only on
                                 B, seed and the number of repetitions / episodes, so two runs of the same target share
                                 them and their difference stays paired at the episode level too (the episodes of runs
                                 on the same target are the same patients). The zero-shot C does not depend on the
                                 episode, so for which='base', metric='c' both settings are identical.
    """
    if episodes not in ("fixed", "resampled"):
        raise ValueError(f"episodes must be 'fixed' or 'resampled', got {episodes!r}")
    L = raw[level]
    ep = (lambda x: x.mean(2)) if episodes == "fixed" else (lambda x: np.take_along_axis(x, raw["epi_idx"], axis=2).mean(2))
    if metric == "c":
        base, base_s, ad, ad_s = L["c_base"], L["cb_star"], L["c_adapted"].mean(1), ep(L["ca_star"])
    elif metric == "ibs":
        if "ia_star" not in L:
            raise ValueError("these replicates have no IBS (predictions without episode calibration rows)")
        base, base_s, ad, ad_s = L["ibs_base"].mean(1), ep(L["ib_star"]), L["ibs_adapted"].mean(1), ep(L["ia_star"])
    else:
        raise ValueError(f"metric must be 'c' or 'ibs', got {metric!r}")
    c, c_star = {"base": (base, base_s), "adapted": (ad, ad_s), "gain": (ad - base, ad_s - base_s)}[which]
    return {"c": c, "c_star": c_star, "key": L["fingerprint"]}


def summary_keys(res: dict) -> dict:
    """Flatten paired_bootstrap_adaptation() output into scalar/list keys for test_results.pkl and W&B.

    Slide level (same rows as test_metric):  test_delta, test_delta_ci_lo/hi, test_delta_se, test_delta_p,
        test_delta_ci_pe_lo/hi, test_delta_se_pe (patients + episodes), test_delta_ci_per_rep, test_delta_p_per_rep,
        test_delta_n_episodes_ci_above0/below0.
    Patient level (mean risk per patient):   test_c_pt_base, test_c_pt_mean, and the same delta keys with
        the prefix test_delta_pt_.
    Absolute C intervals, keyed on the existing point-estimate names
        (slide: test_metric_base / test_metric_mean; patient: test_c_pt_base / test_c_pt_mean):
        <base>_ci_lo/hi, <base>_se, <base>_ci_per_rep,
        <adapted>_ci_lo/hi, <adapted>_se, <adapted>_ci_pe_lo/hi, <adapted>_se_pe, <adapted>_ci_per_rep.
    """
    out = {"test_delta_n_boot": res["n_boot"]}
    for level, pre, kb, ka in (("slide", "test_delta", "test_metric_base", "test_metric_mean"),
                               ("patient", "test_delta_pt", "test_c_pt_base", "test_c_pt_mean")):
        if level not in res:
            continue
        r = res[level]
        out.update({
            f"{kb}_ci_lo": float(r["ci_c_base"][0]), f"{kb}_ci_hi": float(r["ci_c_base"][1]), f"{kb}_se": r["se_c_base"],
            f"{kb}_ci_per_rep": r["ci_c_base_rep"].tolist(),
            f"{ka}_ci_lo": float(r["ci_c_adapted"][0]), f"{ka}_ci_hi": float(r["ci_c_adapted"][1]),
            f"{ka}_se": r["se_c_adapted"],
            f"{ka}_ci_pe_lo": float(r["ci_c_adapted_pe"][0]), f"{ka}_ci_pe_hi": float(r["ci_c_adapted_pe"][1]),
            f"{ka}_se_pe": r.get("se_c_adapted_pe", float("nan")),
            f"{ka}_ci_per_rep": r["ci_c_adapted_rep"].tolist(),
        })
        out.update({
            pre: r["delta"], f"{pre}_ci_lo": float(r["ci"][0]), f"{pre}_ci_hi": float(r["ci"][1]),
            f"{pre}_se": r["se"], f"{pre}_p": r["p"], f"{pre}_se_pe": r["se_pe"],
            f"{pre}_ci_pe_lo": float(r["ci_pe"][0]), f"{pre}_ci_pe_hi": float(r["ci_pe"][1]),
            f"{pre}_per_rep": r["delta_rep"].tolist(),
            f"{pre}_ci_per_rep": r["ci_rep"].tolist(), f"{pre}_p_per_rep": r["p_rep"].tolist(),
            f"{pre}_ci_per_episode": r["ci_episode"].tolist(),
            f"{pre}_n_episodes_ci_above0": r["n_episodes_ci_above0"],
            f"{pre}_n_episodes_ci_below0": r["n_episodes_ci_below0"],
        })
        if level == "patient":
            out.update({"test_c_pt_base": float(r["c_base"].mean()), "test_c_pt_mean": float(r["c_adapted"].mean()),
                        "test_c_pt_base_per_rep": r["c_base"].tolist(),
                        "raw_test_c_pt": r["c_adapted"].tolist()})
        if "ibs" in r:
            out.update(_ibs_summary_keys(r["ibs"], "test_ibs" if level == "slide" else "test_ibs_pt", level))
    return out


def _ibs_summary_keys(ri: dict, pre: str, level: str) -> dict:
    """IBS keys of summary_keys for one level (pre = 'test_ibs' slide level, 'test_ibs_pt' patient level):
        <pre>_base_ci_lo/hi, _se, _ci_pe_lo/hi, _ci_per_rep        zero-shot IBS (mean over episodes' baselines)
        <pre>_mean_ci_lo/hi, _se, _ci_pe_lo/hi, _se_pe, _ci_per_rep adapted IBS (mean over episodes)
        <pre>_delta_ci_lo/hi, _se, _p, _ci_pe_lo/hi, _se_pe, _per_rep, _ci_per_rep, _p_per_rep, _ci_per_episode,
        <pre>_delta_n_episodes_ci_below0 / above0                  Δ = IBS_adapted − IBS_base (< 0 = better)
        raw_<pre>_base (R, E)                                       zero-shot IBS per episode baseline
    Patient level also gets the point estimates <pre>_base, <pre>_mean, <pre>_delta, raw_<pre> (the slide-level ones
    are the trainer's test_ibs_base / test_ibs_mean / test_ibs_delta / raw_test_ibs)."""
    d = f"{pre}_delta"
    out = {
        f"{pre}_base_ci_lo": float(ri["ci_ibs_base"][0]), f"{pre}_base_ci_hi": float(ri["ci_ibs_base"][1]),
        f"{pre}_base_se": ri["se_ibs_base"],
        f"{pre}_base_ci_pe_lo": float(ri["ci_ibs_base_pe"][0]), f"{pre}_base_ci_pe_hi": float(ri["ci_ibs_base_pe"][1]),
        f"{pre}_base_ci_per_rep": ri["ci_ibs_base_rep"].tolist(),
        f"{pre}_mean_ci_lo": float(ri["ci_ibs_adapted"][0]), f"{pre}_mean_ci_hi": float(ri["ci_ibs_adapted"][1]),
        f"{pre}_mean_se": ri["se_ibs_adapted"],
        f"{pre}_mean_ci_pe_lo": float(ri["ci_ibs_adapted_pe"][0]), f"{pre}_mean_ci_pe_hi": float(ri["ci_ibs_adapted_pe"][1]),
        f"{pre}_mean_se_pe": ri.get("se_ibs_adapted_pe", float("nan")),
        f"{pre}_mean_ci_per_rep": ri["ci_ibs_adapted_rep"].tolist(),
        f"{d}_ci_lo": float(ri["ci"][0]), f"{d}_ci_hi": float(ri["ci"][1]), f"{d}_se": ri["se"], f"{d}_p": ri["p"],
        f"{d}_ci_pe_lo": float(ri["ci_pe"][0]), f"{d}_ci_pe_hi": float(ri["ci_pe"][1]), f"{d}_se_pe": ri["se_pe"],
        f"{d}_per_rep": ri["delta_rep"].tolist(), f"{d}_ci_per_rep": ri["ci_rep"].tolist(),
        f"{d}_p_per_rep": ri["p_rep"].tolist(), f"{d}_ci_per_episode": ri["ci_episode"].tolist(),
        f"{d}_n_episodes_ci_below0": ri["n_episodes_ci_below0"], f"{d}_n_episodes_ci_above0": ri["n_episodes_ci_above0"],
        f"raw_{pre}_base": ri["ibs_base"].tolist(),
    }
    if level == "patient":
        out.update({f"{pre}_base": float(ri["ibs_base"].mean()), f"{pre}_mean": float(ri["ibs_adapted"].mean()),
                    d: ri["delta"], f"raw_{pre}": ri["ibs_adapted"].tolist()})
    return out


# ----------------------------------------------------------------------------------------------------------------
# Model-vs-model contrasts and permutation null, on the trainer's test predictions (results/test_predictions.pkl)
# ----------------------------------------------------------------------------------------------------------------
def _rows(rep, which, level):
    """Risk matrix (M, n) of one repetition (M = 1 for the base model, E for the adapted models) at `level`,
    with event (bool), time (float) and the patient id of each row."""
    pids = np.asarray(rep["pids"]).astype(str)
    risks = np.atleast_2d(np.asarray(rep["base"] if which == "base" else rep["adapted"], dtype=np.float64))
    if level == "patient":
        upid, _, ev, tm = _patient_level(pids, risks[0], rep["event"], rep["time"])
        risks = np.stack([_patient_level(pids, r, rep["event"], rep["time"])[1] for r in risks])
        pids = upid
    else:
        ev, tm = rep["event"], rep["time"]
    return risks, np.asarray(ev).astype(bool), np.asarray(tm, dtype=np.float64), pids


def bootstrap_c(reps, which="base", n_boot=1000, seed=0, levels=("slide", "patient")):
    """Bootstrap distribution of the C-index of ONE model (base, or adapted = mean over episodes) on its test rows.

    The resamples are the ones of paired_bootstrap_adaptation with the same seed (same generator, same multinomial
    draw of patient counts over the union of the repetitions' test patients), so two models evaluated on the same
    test rows get PAIRED resamples and can be differenced with contrast().

    Args:
        reps:   list (one per repetition) of dicts pids, time, event, base (n,), adapted (E, n), as in test_predictions.pkl.
        which:  'base' (zero-shot model) or 'adapted' (C averaged over the E adapted models).
    Returns:
        dict keyed by level: c (R,) point estimates, c_star (B, R) bootstrap values, and key (rows_fingerprint:
        test rows of every repetition + B + seed, used to check pairing). The same structure is read from stored
        replicates by model_from_replicates().
    """
    rng = np.random.default_rng(seed)
    union = np.unique(np.concatenate([np.asarray(r["pids"]).astype(str) for r in reps]))
    counts = rng.multinomial(len(union), np.full(len(union), 1.0 / len(union)), size=n_boot)
    out = {}
    for level in levels:
        R = len(reps); c, c_star = np.zeros(R), np.zeros((n_boot, R))
        for k, rep in enumerate(reps):
            risks, ev, tm, row_pid = _rows(rep, which, level)
            w_rows = counts[:, np.searchsorted(union, row_pid)]
            c[k] = np.mean([cindex(r, ev, tm) for r in risks])
            rows = np.arange(len(tm))
            for b in range(n_boot):
                idx = np.repeat(rows, w_rows[b])
                c_star[b, k] = np.mean([cindex(r[idx], ev[idx], tm[idx]) for r in risks])
        out[level] = {"c": c, "c_star": c_star, "key": rows_fingerprint(reps, level, n_boot, seed)}
    return out


def contrast(a, b, alpha=0.05):
    """Paired bootstrap of Δ = C_a − C_b (mean over repetitions) from two bootstrap_c() / model_from_replicates()
    results at ONE level.

    Raises ValueError if the two bootstraps are not paired: different test rows (splits, patients, order, time or
    event), or a different B or seed.
    Returns: dict delta, ci (2,), se, p, delta_rep (R,), ci_rep (R, 2), c_a, c_b (means over repetitions).
    """
    if a["key"] != b["key"]:
        raise ValueError("the two bootstraps are not paired (different test rows, B or seed)")
    q = [100 * alpha / 2, 100 * (1 - alpha / 2)]
    d_rep, d_rep_star = a["c"] - b["c"], a["c_star"] - b["c_star"]
    g_star = d_rep_star.mean(1)
    return {"delta": float(d_rep.mean()), "ci": np.nanpercentile(g_star, q), "se": float(np.nanstd(g_star)),
            "p": _boot_p(g_star), "delta_rep": d_rep, "ci_rep": np.nanpercentile(d_rep_star, q, axis=0).T,
            "c_a": float(a["c"].mean()), "c_b": float(b["c"].mean())}


def permutation_null(reps, which="base", n_perm=1000, alpha=0.05, seed=0, levels=("slide", "patient")):
    """Chance band of THIS model: C-index when its own risks are kept and the patients' outcomes are permuted.

    Within each repetition's test set, the (time, event) pairs are permuted across PATIENTS (a patient's slides keep
    sharing one outcome) and the model's real risk scores are kept, so the null reflects the model's own score
    distribution (ties, slides per patient) while the risk-outcome link is broken. Each repetition is permuted
    independently (its test set keeps exactly its own outcomes); the statistic is the mean over repetitions
    (and over episodes for which='adapted'), as for c_base / c_adapted.

    Returns: dict keyed by level: lo, hi ([alpha/2, 1 − alpha/2] quantiles, mean over repetitions),
        lo_rep0, hi_rep0 (first repetition only), c_null (n_perm, R).
    """
    rng = np.random.default_rng(seed)
    q = [100 * alpha / 2, 100 * (1 - alpha / 2)]
    out = {}
    for level in levels:
        c_null = np.zeros((n_perm, len(reps)))
        for k, rep in enumerate(reps):
            risks, ev, tm, row_pid = _rows(rep, which, level)
            upid, inv = np.unique(row_pid, return_inverse=True)            # rows -> patients
            first = np.zeros(len(upid), dtype=int); first[inv[::-1]] = np.arange(len(row_pid))[::-1]
            ev_p, tm_p = ev[first], tm[first]                              # one outcome per patient
            for j in range(n_perm):
                perm = rng.permutation(len(upid))[inv]                     # patient-level permutation, broadcast to rows
                c_null[j, k] = np.mean([cindex(r, ev_p[perm], tm_p[perm]) for r in risks])
        g = np.nanmean(c_null, axis=1)
        lo, hi = np.nanpercentile(g, q); lo0, hi0 = np.nanpercentile(c_null[:, 0], q)
        out[level] = {"lo": float(lo), "hi": float(hi), "lo_rep0": float(lo0), "hi_rep0": float(hi0), "c_null": c_null}
    return out
