# test_checkpoint_settings.py
"""Contrastive loss kept from the base config; per-modality meta inner loop checked against the checkpoint.
Needs only pyyaml + pytest (no torch)."""
import copy
from pathlib import Path

import pytest
import yaml

from camel.utils.gen_configs import define_loss_settings, generate_config
from camel.utils.checkpoint_settings import checkpoint_mismatches, assert_matches_checkpoint

CFG_DIR = Path(__file__).resolve().parents[1] / "configs" / "Exp04"


def _base(lam=0.0, margin=0.0, mods=("wsi", "rna")):
    return {"experiment": {"name": "x"}, "data": {}, "cohorts": {}, "adaptation": {},
            "models": {"rna_encoder": {}, "wsi_encoder": {}, "surv_head": {}}, "modalities": list(mods),
            "train": {"source_val_ratio": 0.15, "num_workers": 0, "checkpoint": {"save_every": 0},
                      "loss": {"_type": "cox_contr", "margin": margin, "lambda_cos": lam}}}


# ---------------------------------------------------------------- 1. contrastive loss in generate_config
@pytest.mark.parametrize("lam,margin", [(0.1, 0.0), (0.1, 0.3), (0.5, 0.2)])
def test_contrastive_loss_kept_from_base(lam, margin):
    for run_mode in ("test", "train_test"):
        cfg = generate_config(_base(lam, margin), "TCGA-T", "survival", "MM_Contrastive", "meta", run_mode)
        assert cfg["train"]["loss"] == {"_type": "cox_contr", "margin": margin, "lambda_cos": lam}


def test_contrastive_defaults_only_without_weight():
    assert define_loss_settings("survival", "MM_Contrastive", {"lambda_cos": 0.0, "margin": 0.0}) == \
        {"type": "cox_contr", "lambda_cos": 1.0, "margin": 0.3}
    assert define_loss_settings("survival", "MM_Contrastive", None)["lambda_cos"] == 1.0
    assert define_loss_settings("survival", "MM", {"lambda_cos": 0.1, "margin": 0.3}) == \
        {"type": "cox", "lambda_cos": 0.0, "margin": 0.0}                     # plain MM: never contrastive


def test_generate_config_does_not_mutate_base():
    b = _base(0.1, 0.0); before = copy.deepcopy(b)
    generate_config(b, "TCGA-T", "survival", "MM_Contrastive", "pretrain", "test")
    assert b == before


@pytest.mark.parametrize("fname,lam,margin", [("Exp04_MMcon_best_pretrain_glad-sweep-2.yaml", 0.1, 0.0),
                                              ("Exp04_MMcon_best_metaMIX_good-sweep-4.yaml", 0.1, 0.3)])
def test_exp04_mmcontr_configs(fname, lam, margin):
    base = yaml.safe_load((CFG_DIR / fname).read_text())
    cfg = generate_config(base, "TCGA-BRCA", "survival", "MM_Contrastive", base["learning_method"], "test")
    assert (cfg["train"]["loss"]["lambda_cos"], cfg["train"]["loss"]["margin"]) == (lam, margin)


# ---------------------------------------------------------------- 2. checkpoint consistency
def _ckpt(tmp_path, train):
    run = tmp_path / "sweep" / "some-sweep-1"
    (run / "configs").mkdir(parents=True); (run / "checkpoints").mkdir()
    (run / "configs" / "some-sweep-1_config.yaml").write_text(yaml.safe_dump({"train": train}))
    return run / "checkpoints"


def _meta_train(k, lr):
    return {"k_steps_inn": k, "optimizer": {"inner": {"name": "sgd", "lr": lr, "weight_decay": 0.01}}}


def _run_cfg(adapt_file, lam=0.0, margin=0.0, mods=("rna",)):
    a = yaml.safe_load((CFG_DIR / adapt_file).read_text())
    return {"modalities": list(mods), "adaptation": a,
            "train": {"loss": {"_type": "cox", "lambda_cos": lam, "margin": margin}}}


@pytest.mark.parametrize("adapt_file,k,lr,ok", [
    ("Exp04_adapt_methods_RNA.yaml", 3, 1e-3, True),      # absurd-sweep-1
    ("Exp04_adapt_methods.yaml",     3, 1e-3, False),     # old shared file: RNA at 5x its inner lr
    ("Exp04_adapt_methods_WSI.yaml", 5, 5e-3, True),      # summer-sweep-4
    ("Exp04_adapt_methods.yaml",     5, 5e-3, False),     # old shared file: K = 3 instead of 5
    ("Exp04_adapt_methods_WSI.yaml", 5, 1e-2, False),     # smart-sweep-1 (MeL-BC) needs its own file
    ("Exp04_adapt_methods.yaml",     3, 5e-3, True),      # zany-sweep-1 / good-sweep-4
])
def test_meta_inner_loop(tmp_path, adapt_file, k, lr, ok):
    ck = _ckpt(tmp_path, {"meta": _meta_train(k, lr), "loss": {"lambda_cos": 0.0}})
    bad = checkpoint_mismatches(_run_cfg(adapt_file), ck, ["head", "meta"])
    assert (bad == []) == ok, bad
    assert checkpoint_mismatches(_run_cfg(adapt_file), ck, ["head"]) == []    # only checked for meta cells


def test_pretrain_checkpoint_has_no_inner_loop(tmp_path):
    ck = _ckpt(tmp_path, {"pretrain": {"n_epochs": 50}, "loss": {"lambda_cos": 0.0}})
    assert checkpoint_mismatches(_run_cfg("Exp04_adapt_methods.yaml"), ck, "meta") == []


def test_contrastive_loss_mismatch(tmp_path):
    ck = _ckpt(tmp_path, {"meta": _meta_train(3, 5e-3), "loss": {"lambda_cos": 0.1, "margin": 0.3}})
    mm = ("wsi", "rna")
    assert checkpoint_mismatches(_run_cfg("Exp04_adapt_methods.yaml", 0.1, 0.3, mm), ck, "full") == []
    bad = checkpoint_mismatches(_run_cfg("Exp04_adapt_methods.yaml", 1.0, 0.3, mm), ck, "full")   # old Exp04 runs
    assert len(bad) == 1 and "lambda_cos" in bad[0]
    with pytest.raises(ValueError, match="lambda_cos"):
        assert_matches_checkpoint(_run_cfg("Exp04_adapt_methods.yaml", 1.0, 0.0, mm), ck, "meta")


def test_no_checkpoint_no_check():
    assert checkpoint_mismatches(_run_cfg("Exp04_adapt_methods.yaml"), None, "meta") == []


def test_adapt_files_differ_only_in_meta():
    files = [yaml.safe_load((CFG_DIR / f).read_text()) for f in
             ("Exp04_adapt_methods.yaml", "Exp04_adapt_methods_RNA.yaml", "Exp04_adapt_methods_WSI.yaml")]
    strip = lambda c: {**c, "adapt_method_params": {k: v for k, v in c["adapt_method_params"].items() if k != "meta"}}
    assert strip(files[0]) == strip(files[1]) == strip(files[2])
