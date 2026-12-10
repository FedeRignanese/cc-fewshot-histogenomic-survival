"""Unit tests for camel.training.paired_bootstrap (run: python -m pytest -q test_paired_bootstrap.py)."""
import time
import numpy as np, torch
from torchsurv.metrics.cindex import ConcordanceIndex
try:
    from camel.training.paired_bootstrap import paired_bootstrap_adaptation, cindex, _patient_level, summary_keys
except ImportError:
    from paired_bootstrap import paired_bootstrap_adaptation, cindex, _patient_level, summary_keys

def _ts(r, e, t):   # exactly the trainer's call (_eval_surv_model)
    return float(ConcordanceIndex()(torch.tensor(r).float(), torch.tensor(e).bool(), torch.tensor(t).float()))

def _cohort(rng, n_pat=80, max_slides=3):
    """Slide-level rows: patients with 1..max_slides slides sharing time/event; latent prognosis z."""
    ns = rng.integers(1, max_slides + 1, n_pat)
    pid = np.repeat([f"P{i}" for i in range(n_pat)], ns)
    z = rng.normal(size=n_pat)
    t = np.round(rng.exponential(np.exp(-z)) * 50) + 1; e = rng.random(n_pat) < 0.45
    idx = np.repeat(np.arange(n_pat), ns)
    return pid, z[idx], t[idx], e[idx].astype(int)

def test_cindex_is_trainer_torchsurv_call():
    rng = np.random.default_rng(0)
    for _ in range(50):
        n = rng.integers(10, 200); t = rng.integers(1, 30, n).astype(float); e = rng.random(n) < .4; e[0] = True
        r = np.round(rng.normal(size=n), rng.integers(0, 3))
        assert cindex(r, e, t) == _ts(r, e, t)
    assert np.isnan(cindex([1., 2.], [0, 0], [3., 4.]))          # no comparable pair

def test_point_estimates_match_trainer():
    rng = np.random.default_rng(0)
    pid, z, t, e = _cohort(rng)
    base = z + rng.normal(size=len(z)); ad = np.stack([z + rng.normal(size=len(z)) for _ in range(3)])
    res = paired_bootstrap_adaptation([dict(pids=pid, time=t, event=e, base=base, adapted=ad)], n_boot=20)
    assert res["slide"]["c_base"][0] == _ts(base, e, t)
    assert all(res["slide"]["c_adapted"][0, k] == _ts(ad[k], e, t) for k in range(3))

def test_patient_level_mean_risk():
    pid = np.array(["a", "a", "b", "c", "c", "c"]); r = np.array([1., 3., 0., 1., 2., 6.])
    u, rp, ev, tm = _patient_level(pid, r, np.array([1, 1, 0, 1, 1, 1]), np.array([5, 5, 9, 2, 2, 2]))
    assert list(u) == ["a", "b", "c"] and np.allclose(rp, [2, 0, 3]) and list(tm) == [5, 9, 2] and list(ev) == [1, 0, 1]

def test_paired_ci_narrower_than_unpaired():
    rng = np.random.default_rng(2)
    pid, z, t, e = _cohort(rng, 100)
    base = z + rng.normal(size=len(z)); ad = (base + 0.4 * rng.normal(size=len(z)))[None]   # correlated models
    s = paired_bootstrap_adaptation([dict(pids=pid, time=t, event=e, base=base, adapted=ad)], n_boot=300,
                                    levels=("slide",))["slide"]
    upid = np.unique(pid); se = []
    for r in (base, ad[0]):                     # unpaired: separate bootstraps of each model
        cs = []
        for _ in range(200):
            idx = np.concatenate([np.where(pid == p)[0] for p in rng.choice(upid, len(upid))])
            cs.append(cindex(r[idx], e[idx], t[idx]))
        se.append(np.std(cs))
    assert s["se"] < 0.6 * np.hypot(*se)

def test_null_coverage():
    """Adapted = base-like model with exchangeable noise (true Δ = 0): the 95 % CI should cover 0 in ≈95 % of cohorts."""
    rng = np.random.default_rng(3); cover = []
    for _ in range(40):
        pid, z, t, e = _cohort(rng, 70)
        base = z + rng.normal(size=len(z)); ad = (z + rng.normal(size=len(z)))[None]
        ci = paired_bootstrap_adaptation([dict(pids=pid, time=t, event=e, base=base, adapted=ad)], n_boot=200,
                                         seed=int(rng.integers(1e6)), levels=("slide",))["slide"]["ci"]
        cover.append(ci[0] <= 0 <= ci[1])
    assert 0.85 <= np.mean(cover) <= 1.0, np.mean(cover)

def test_keys_and_runtime_estimate():
    """5 overlapping test sets × 25 episodes, both levels; B = 20 here, runtime extrapolated to B = 1000."""
    rng = np.random.default_rng(4); reps = []
    pid_all, z, t, e = _cohort(rng, 1000)
    upid = np.unique(pid_all)
    for r in range(5):
        test = np.isin(pid_all, rng.choice(upid, 210, replace=False))
        b = z[test] + rng.normal(size=test.sum())
        reps.append(dict(pids=pid_all[test], time=t[test], event=e[test], base=b,
                         adapted=np.stack([b + 0.5 * rng.normal(size=test.sum()) for _ in range(25)])))
    t0 = time.time(); res = paired_bootstrap_adaptation(reps, n_boot=20); dt = time.time() - t0
    k = summary_keys(res)
    assert k["test_delta_ci_lo"] <= k["test_delta"] <= k["test_delta_ci_hi"]
    assert {"test_delta_pt", "test_c_pt_base", "test_delta_ci_pe_lo"} <= set(k)
    print(f"\n  B=20: {dt:.1f}s -> B=1000 ≈ {dt * 50 / 60:.1f} min (5 reps × 25 episodes, slide + patient)")
