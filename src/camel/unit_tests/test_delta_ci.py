"""Paired bootstrap CI of Δ = C_adapted − C_base is reported by the fixed-split protocol."""
import numpy as np, pandas as pd
from camel.unit_tests.test_adaptation import make_model, trainer   # noqa: F401  (fixture)

def test_delta_ci_keys_and_consistency(trainer):
    trainer.cfg["adaptation"]["method"] = "full"
    trainer.cfg["adaptation"]["reps"] = 2
    trainer.cfg["adaptation"]["bootstrap"] = {"n_boot": 200, "alpha": 0.05, "seed": 0}
    res = trainer.run_test(trainer.target_df, make_model(), adapt_method="full")
    raw, base = np.array(res["raw_test_metrics"]), np.array(res["test_metric_base_per_rep"])
    assert np.isclose(res["test_delta"], (raw.mean(1) - base).mean(), atol=1e-6)
    assert res["test_delta_ci_lo"] <= res["test_delta"] <= res["test_delta_ci_hi"]
    assert res["test_delta_pt_ci_lo"] <= res["test_delta_pt"] <= res["test_delta_pt_ci_hi"]
    assert np.array(res["test_delta_ci_per_episode"]).shape == raw.shape + (2,)
    assert len(res["test_delta_ci_per_rep"]) == 2 and 0 <= res["test_delta_p"] <= 1
    preds = pd.read_pickle(trainer.output_dir / "results" / "test_predictions.pkl")
    assert len(preds) == 2 and preds[0]["adapted"].shape == (raw.shape[1], len(preds[0]["pids"]))
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()
           if k.startswith(("test_delta", "test_c_pt")) and not isinstance(v, list)})
