"""
Tests for the shared target-adaptation methods (full / head / lp_ft / llrd / meta).

Runs on CPU with synthetic survival data and the real MMSNet (RNA MLP + MIL-Lab ABMIL).
MIL-Lab must be on PYTHONPATH (as on the cluster). Run:
    PYTHONPATH=src:/path/to/MIL-Lab pytest -q src/camel/unit_tests/test_adaptation.py
"""
import copy
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from torch.utils.data import Dataset

from camel.mymodels.encoders import MLP, MILEncoder
from camel.mymodels.multimodal import MMSNet
from camel.training.adaptation import build_stages, set_trainable, train_mode, trainable_names
from camel.training.metatrainer import ReptileTrainer
from camel.utils.train_utils import _get_layer_wise_param_groups, get_optimizer

ADAPT_YAML = Path(__file__).parents[1] / "configs" / "adaptation" / "adapt_methods.yaml"
D_RNA, D_WSI = 64, 768
LOG = logging.getLogger("test_adaptation")


# ----------------------------------------------------------------------------- fixtures
class SynthDset(Dataset):
    """Slide-level synthetic dataset with the same (x, y, meta) contract as MMSlideDset."""
    def __init__(self, df):
        self.df = df.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        g = torch.Generator().manual_seed(int(r.slide_id.split("_")[1]))
        x = {"rna": torch.randn(D_RNA, generator=g), "wsi": torch.randn(12, D_WSI, generator=g)}
        return x, torch.tensor([float(r.time), float(r.event)]), {"patient_id": r.patient_id}


class SynthTrainer(ReptileTrainer):
    def _build_dataset(self, df):
        return SynthDset(df)


def make_df(n_patients=60, cohort="TCGA-T", seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_patients):
        for s in range(rng.integers(1, 3)):                     # 1-2 slides per patient
            rows.append(dict(patient_id=f"{cohort}_{p}", slide_id=f"s_{len(rows) + 1000 * seed}",
                             sample_id=f"r_{p}", project_id=cohort, rna=1, wsi=1, pathway_label=0,
                             time=float(rng.exponential(500) + 1), event=int(p % 3 == 0)))
    return pd.DataFrame(rows)


def make_cfg(epochs=2):
    adapt = yaml.safe_load(open(ADAPT_YAML))
    adapt["protocol_params"]["fixed_split"].update(n_episodes=3, episode_size=12)
    adapt["reps"] = 1                                       # tests set reps explicitly; independent of the shipped default
    for blk in adapt["adapt_method_params"].values():
        for stage in (blk.values() if "lp" in blk else [blk]):
            if "epochs" in stage:
                stage["epochs"] = epochs
    return {"task": "survival", "modalities": ["rna", "wsi"], "experiment": {"seed": 333},
            "cohorts": {"source": ["TCGA-S"], "target": "TCGA-T"},
            "train": {"num_workers": 0, "loss": {"lambda_cos": 0.0, "margin": 0.0}},
            "adaptation": adapt}


def make_model():
    torch.manual_seed(0)
    rna = MLP(in_dim=D_RNA, layer_sizes=[32, 16], activation="tanh", dropout=0.3)
    wsi = MILEncoder("abmil.base.conch_v15", num_classes=1)
    return MMSNet(rna, wsi, fusion="concat", head_layer_sizes=[8], head_out_dim=1,
                  head_activation="tanh", head_dropout=0.3)


@pytest.fixture
def trainer(tmp_path):
    target = make_df()
    return SynthTrainer(cfg=make_cfg(), index_df=target, source_df=make_df(cohort="TCGA-S", seed=1),
                        val_df=make_df(30, cohort="TCGA-S", seed=2), target_df=target,
                        modality="multimodal", output_dir=tmp_path, logger=LOG, device=torch.device("cpu"))


def params_of(model, prefix):
    return {n: p.detach().clone() for n, p in model.named_parameters() if n.startswith(prefix)}


def same(a, b):
    return all(torch.equal(a[k], b[k]) for k in a)


# ----------------------------------------------------------------------------- LLRD
def test_llrd_groups_are_per_layer_and_cover_all_params():
    model = make_model()
    groups = _get_layer_wise_param_groups(model, decay=0.5)
    depth = {g["_label"]: g["_depth"] for g in groups}
    assert depth["surv_head.pred_head"] == 0 and depth["surv_head.encoder.0"] == 1
    assert depth["rna_encoder.encoder.3"] == depth["wsi_encoder.mil_model.model.global_attn"] == 2
    assert depth["rna_encoder.encoder.0"] == depth["wsi_encoder.mil_model.model.patch_embed"] == 3
    # unused ABMIL classifier ends in the safety-net group; every trainable param is covered once
    assert depth["unassigned"] == 3
    ids = [id(p) for g in groups for p in g["params"]]
    assert len(ids) == len(set(ids)) == len(list(model.parameters()))


def test_llrd_optimizer_lrs_and_frozen_params_skipped():
    model = make_model()
    set_trainable(model, "head")
    opt = get_optimizer(model, {"name": "adam", "lr": 1e-3, "lr_decay": 0.5})
    assert sorted(g["lr"] for g in opt.param_groups) == [5e-4, 1e-3]          # only the 2 head layers
    flat = get_optimizer(make_model(), {"name": "adam", "lr": 1e-3, "lr_decay": 1.0})
    assert len(flat.param_groups) == 1


def test_stage_validation():
    cfg = make_cfg()["adaptation"]
    assert [s.scope for s in build_stages("lp_ft", cfg)] == ["head", "all"]
    assert build_stages("meta", cfg)[0].uses_steps
    bad = copy.deepcopy(cfg)
    bad["adapt_method_params"]["llrd"]["optimizer"]["lr_decay"] = 1.0
    with pytest.raises(ValueError):
        build_stages("llrd", bad)
    bad["adapt_method_params"]["full"]["optimizer"]["lr_decay"] = 0.8
    with pytest.raises(ValueError):
        build_stages("full", bad)
    assert build_stages("lora", cfg)[0].scope == "lora"
    bad["adapt_method_params"]["lora"]["lora"]["rank"] = 0
    with pytest.raises(ValueError):
        build_stages("lora", bad)
    with pytest.raises(ValueError):
        build_stages("dora", cfg)


# ----------------------------------------------------------------------------- scopes
def test_frozen_branches_run_in_eval_mode():
    model = make_model()
    set_trainable(model, "head")
    train_mode(model)
    assert not model.rna_encoder.training and not model.wsi_encoder.training and model.surv_head.training
    x = torch.randn(1, D_RNA)
    assert torch.equal(model.rna_encoder(x), model.rna_encoder(x))        # no dropout noise on frozen features
    set_trainable(model, "all")
    train_mode(model)
    assert all(m.training for m in model.modules())


def test_set_trainable_respects_build_time_freezing():
    model = make_model()
    model.wsi_encoder.freeze()
    allowed = trainable_names(model)
    set_trainable(model, "all", allowed)
    assert not any(p.requires_grad for p in model.wsi_encoder.parameters())


# ----------------------------------------------------------------------------- adaptation
@pytest.mark.parametrize("method", ["full", "head", "lp_ft", "llrd", "lora", "meta"])
def test_adapt_model_updates_the_right_parameters(trainer, method):
    base = make_model()
    epi = trainer.target_df[trainer.target_df.patient_id.isin(trainer.target_df.patient_id.unique()[:12])]
    adapted = trainer._adapt_model(base, epi, method)

    head_changed = not same(params_of(base, "surv_head."), params_of(adapted, "surv_head."))
    enc_changed = not same(params_of(base, "rna_encoder."), params_of(adapted, "rna_encoder."))
    assert head_changed
    assert enc_changed == (method != "head")
    assert same(params_of(base, ""), params_of(make_model(), ""))           # base model untouched
    assert all(p.requires_grad for p in adapted.parameters())               # flags restored


def _forward(model, seed=1):
    g = torch.Generator().manual_seed(seed)
    model.eval()
    with torch.no_grad():
        return model(torch.randn(1, D_RNA, generator=g), torch.randn(1, 12, D_WSI, generator=g), return_embeds=False)


def test_lora_injection_targets_and_zero_init():
    from camel.mymodels.lora import inject_lora, merge_lora
    model, ref = make_model(), make_model()
    wrapped = inject_lora(model, rank=4, alpha=8)
    assert wrapped == ["rna_encoder.encoder.0", "rna_encoder.encoder.3",
                       "wsi_encoder.mil_model.model.patch_embed.0",
                       "wsi_encoder.mil_model.model.global_attn.attention_a.0",
                       "wsi_encoder.mil_model.model.global_attn.attention_b.0"]   # attention_c (384->1), classifier skipped
    assert torch.equal(_forward(model), _forward(ref))                            # B = 0 -> identical function
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "lora_B" in n:
                p.normal_()
    out_lora = _forward(model)
    assert merge_lora(model) == 5
    assert torch.allclose(_forward(model), out_lora, atol=1e-5)                   # merge is exact
    assert list(model.state_dict()) == list(ref.state_dict())                     # original architecture


def test_lora_adaptation_is_low_rank_and_head_trained(trainer):
    base = make_model()
    epi = trainer.target_df[trainer.target_df.patient_id.isin(trainer.target_df.patient_id.unique()[:12])]
    rank = trainer.cfg["adaptation"]["adapt_method_params"]["lora"]["lora"]["rank"]
    adapted = trainer._adapt_model(base, epi, "lora")
    for name in ["rna_encoder.encoder.0.weight", "wsi_encoder.mil_model.model.patch_embed.0.weight"]:
        delta = adapted.state_dict()[name] - base.state_dict()[name]
        assert 0 < torch.linalg.matrix_rank(delta) <= rank
    for name in ["rna_encoder.encoder.0.bias", "wsi_encoder.mil_model.model.global_attn.attention_c.weight"]:
        assert torch.equal(adapted.state_dict()[name], base.state_dict()[name])   # biases / skipped layers frozen
    assert not same(params_of(base, "surv_head."), params_of(adapted, "surv_head."))


def test_lora_with_llrd_groups():
    from camel.mymodels.lora import inject_lora
    model = make_model()
    inject_lora(model, rank=4, alpha=8)
    set_trainable(model, "lora")
    groups = {g["_label"]: g for g in _get_layer_wise_param_groups(model, 0.5)}
    assert "unassigned" not in groups                                            # every LoRA param has a depth
    assert groups["rna_encoder.encoder.0"]["_depth"] == 3
    assert all("lora_" in n or n.startswith("surv_head.") for n, p in model.named_parameters() if p.requires_grad)


def test_target_episodes_are_identical_across_strategies(trainer):
    train_df, _ = trainer._split_target(trainer.target_df, 0.2, seed=333)
    a = trainer._sample_target_episodes(train_df, 5, 12, 0.3, seed=333)
    trainer.rng.random(1000)                                                # e.g. meta-training consumed self.rng
    b = trainer._sample_target_episodes(train_df, 5, 12, 0.3, seed=333)
    assert a == b
    # ... and equal to what the previous implementation drew with a fresh self.rng
    trainer.rng = np.random.default_rng(333)
    legacy = [trainer.sample_task(train_df, mode="by_cohort", n_patients=12, uncensored_ratio=0.3) for _ in range(5)]
    assert a == legacy


@pytest.mark.parametrize("early_stopping", ["train_loss", "none", "source_val"])
def test_run_test_end_to_end(trainer, early_stopping):
    trainer.cfg["adaptation"].update(method="lp_ft", early_stopping=early_stopping)
    res = trainer.run_test(trainer.target_df, make_model(), adapt_method="finetune")
    assert res["adaptation_method"] == "lp_ft" and res["early_stopping"] == early_stopping
    assert np.array(res["raw_test_metrics"]).shape == (1, 3)
    assert 0.0 <= res["test_metric_mean"] <= 1.0
    assert (trainer.output_dir / "results" / "test_results.pkl").exists()


def test_repeated_splits(trainer):
    trainer.cfg["adaptation"].update(method="head", reps=1)
    single = trainer.run_test(trainer.target_df, make_model())
    trainer.cfg["adaptation"]["reps"] = 3
    res = trainer.run_test(trainer.target_df, make_model())
    assert np.array(res["raw_test_metrics"]).shape == (3, 3) and res["rep_seeds"] == [333, 334, 335]
    # rep 0 == previous single-split protocol (same split, episodes, seeds -> same numbers)
    assert res["raw_test_metrics"][0] == single["raw_test_metrics"][0]
    assert res["test_metric_base_per_rep"][0] == single["test_metric_base"]
    # each repetition has new test patients, and its episodes never touch its own test set
    tests = [set(t) for t in res["test_patient_ids"]]
    assert tests[0] != tests[1] != tests[2]
    for test_ids, episodes in zip(res["test_patient_ids"], res["episode_patient_ids"]):
        assert not set(test_ids) & set(sum(episodes, []))
    assert np.isclose(res["test_metric_mean"] - res["test_metric_base"], np.mean(res["test_metric_delta_per_rep"]))


def test_legacy_default_when_method_unset(trainer):
    trainer.cfg["adaptation"]["method"] = None
    assert trainer.run_test(trainer.target_df, make_model(), adapt_method="meta")["adaptation_method"] == "meta"


def test_direct_learning_uses_shared_recipe(trainer):
    trainer.cfg["adaptation"]["method"] = "head"
    _, res = trainer.run_direct_learning(make_model())
    assert res["adaptation_method"] == "head"


# ----------------------------------------------------------------------------- config plumbing
def test_generate_config_keeps_shared_recipes():
    from camel.utils.gen_configs import generate_config
    base = {"experiment": {"name": "x"}, "data": {}, "cohorts": {}, "models": {"rna_encoder": {}, "surv_head": {}},
            "train": {"loss": {}}, "adaptation": make_cfg()["adaptation"]}
    base["adaptation"]["adapt_method_params"]["finetune"] = {"epochs": 1, "optimizer": {}}
    cfg = generate_config(base, "TCGA-T", "survival", "RNA_only", learning_method="pretrain", run_mode="test")
    kept = set(cfg["adaptation"]["adapt_method_params"])
    assert {"full", "head", "lp_ft", "llrd", "finetune"} <= kept and "meta" not in kept


COMMON_TRAIN = {"source_val_ratio", "num_workers", "loss", "checkpoint"}


def _base_for_gen():
    return {"experiment": {"name": "x"}, "data": {}, "cohorts": {}, "adaptation": make_cfg()["adaptation"],
            "models": {"rna_encoder": {}, "wsi_encoder": {}, "surv_head": {}},
            "train": {"source_val_ratio": 0.15, "num_workers": 0, "checkpoint": {"save_every": 0},
                      "loss": {"_type": None, "margin": 0.0, "lambda_cos": 0.0},
                      "meta": {"k": 1}, "pretrain": {"k": 2}, "direct": {"k": 3}}}


@pytest.mark.parametrize("learning_method,run_mode,blocks", [
    ("direct", "train_test", {"direct"}),
    ("pretrain", "sweep", {"pretrain"}), ("pretrain", "train", {"pretrain"}),
    ("pretrain", "train_test", {"pretrain"}), ("pretrain", "test", set()),
    ("meta", "train", {"meta"}), ("meta", "test", set()),
    ("pretrain_meta", "train", {"pretrain", "meta"}), ("pretrain_meta", "test", set()),
])
def test_generate_config_train_section(learning_method, run_mode, blocks):
    from camel.utils.gen_configs import generate_config
    cfg = generate_config(_base_for_gen(), "TCGA-T", "survival", "MM", learning_method, run_mode)
    assert set(cfg["train"]) == COMMON_TRAIN | blocks
    assert ("adaptation" in cfg) == (run_mode in ("test", "train_test"))


@pytest.mark.parametrize("adaptation", [None, {}, {"protocol": "fixed_split", "adapt_method_params": None}])
def test_generate_config_accepts_empty_adaptation(adaptation, tmp_path):
    """e.g. a meta config with an empty `adapt_method_params:` key; recipes then come from --adapt_config."""
    import types
    from camel.utils.gen_configs import generate_config
    from camel.experiment_runner_wandb import ExperimentRunner as ER
    base = _base_for_gen()
    base["adaptation"] = adaptation
    cfg = generate_config(base, "TCGA-T", "survival", "MM", "meta", "test")
    path = tmp_path / "cfg.yaml"
    yaml.safe_dump(cfg, open(path, "w"))
    me = types.SimpleNamespace(_deep_merge=ER._deep_merge,
                               _apply_config_overrides=lambda c, o: ER._apply_config_overrides(None, c, o))
    merged = ER.load_config(me, str(path), {"adaptation.method": "lora"}, str(ADAPT_YAML))["adaptation"]
    assert merged["method"] == "lora" and build_stages("lora", merged)[0].scope == "lora"


def _wsi_fixture(tmp_path, n=4, missing=(1, 3)):
    """n slides; files for indices in `missing` are not created. Returns (paths_csv, slide_df, src_dir)."""
    node, src = tmp_path / "md0", tmp_path / "src"
    node.mkdir(); src.mkdir()
    rows = []
    for i in range(n):
        name = f"S{i}.h5"
        (src / name).touch()
        if i not in missing:
            (node / name).touch()
        rows.append({"slide_id": f"S{i}", "slide_path": str(node / name)})
    pd.DataFrame(rows).to_csv(tmp_path / "paths.csv", index=False)
    df = pd.DataFrame({"slide_id": [f"S{i}" for i in range(n)], "patient_id": [f"P{i // 2}" for i in range(n)],
                       "project_id": "TCGA-T"})
    return str(tmp_path / "paths.csv"), df, src


def test_find_missing_wsi(tmp_path):
    from camel.data.check_wsi_embeddings import find_missing_wsi
    paths_csv, df, _ = _wsi_fixture(tmp_path)
    missing = find_missing_wsi(list(df["slide_id"]) + ["NOT_IN_TABLE"], paths_csv)
    assert dict(zip(missing["slide_id"], missing["reason"])) == {
        "S1": "file not found", "S3": "file not found", "NOT_IN_TABLE": "not in paths table"}


def test_runner_wsi_check_fails_fast_or_drops(tmp_path):
    import types
    from camel.experiment_runner_wandb import ExperimentRunner as ER
    paths_csv, df, _ = _wsi_fixture(tmp_path)
    (tmp_path / "logs").mkdir()
    me = types.SimpleNamespace(cfg={"data": {"wsi": {"master_paths_df": paths_csv}}}, logger=LOG, exp_dir=tmp_path)
    src, val, tgt = df.iloc[:2], None, df.iloc[2:]
    with pytest.raises(FileNotFoundError, match="2/4 WSI embedding files missing"):
        ER._check_wsi_files(me, src, val, tgt)
    assert len(list((tmp_path / "logs").glob("missing_wsi_*.csv"))) == 1
    me.cfg["data"]["wsi"]["drop_missing"] = True
    s2, v2, t2 = ER._check_wsi_files(me, src, val, tgt)
    assert list(s2["slide_id"]) == ["S0"] and v2 is None and list(t2["slide_id"]) == ["S2"]
    (tmp_path / "complete").mkdir()
    paths_ok, complete, _ = _wsi_fixture(tmp_path / "complete", missing=())
    me.cfg["data"]["wsi"] = {"master_paths_df": paths_ok}
    assert ER._check_wsi_files(me, complete, None, None)[0] is complete       # nothing missing -> unchanged


def test_check_wsi_cli(tmp_path):
    from camel.data.check_wsi_embeddings import main
    paths_csv, df, src = _wsi_fixture(tmp_path)
    df.to_csv(tmp_path / "index.csv")
    out = tmp_path / "missing.csv"
    assert main(["--index", str(tmp_path / "index.csv"), "--paths", paths_csv,
                 "--source_dirs", str(src), "--out", str(out)]) == 1
    rep = pd.read_csv(out)
    assert set(rep["slide_id"]) == {"S1", "S3"} and rep["source_copy"].notna().all()
    assert main(["--index", str(tmp_path / "index.csv"), "--paths", paths_csv, "--cohorts", "OTHER",
                 "--out", str(out)]) == 0                                       # no slides selected -> OK


def test_generate_config_does_not_mutate_base():
    from camel.utils.gen_configs import generate_config
    base = _base_for_gen()
    before = copy.deepcopy(base)
    contr = generate_config(base, "TCGA-T", "survival", "MM_Contrastive", "meta", "train")
    plain = generate_config(base, "TCGA-T", "survival", "MM", "meta", "train")
    assert base == before
    assert contr["train"]["loss"] == {"_type": "cox_contr", "margin": 0.3, "lambda_cos": 1.0}
    assert plain["train"]["loss"] == {"_type": "cox", "margin": 0.0, "lambda_cos": 0.0}   # no margin carry-over


def test_collector_reports_paired_episodes(tmp_path):
    import json
    from camel.utils.collect_adaptation_results import collect
    target = make_df()
    for strategy in ["pretrain", "meta"]:
        for method in ["head", "full"]:
            run = tmp_path / strategy / method
            (run / "configs").mkdir(parents=True)
            cfg = make_cfg()
            cfg["adaptation"]["method"] = method
            yaml.safe_dump(cfg, open(run / "configs" / "r_config.yaml", "w"))
            json.dump({"learning_method": strategy}, open(run / "metadata.json", "w"))
            tr = SynthTrainer(cfg=cfg, index_df=target, target_df=target, val_df=None, modality="multimodal",
                              output_dir=run, logger=LOG, device=torch.device("cpu"))
            if strategy == "meta":
                tr.rng.random(500)                    # strategy-specific RNG history must not change episodes
            tr.run_test(target, make_model())
    df = collect(tmp_path)
    assert len(df) == 4 and df["episodes_hash"].nunique() == 1
    assert set(df["adaptation"]) == {"head", "full"} and set(df["model"]) == {"WSI+RNA"}


def test_deep_merge():
    from camel.experiment_runner_wandb import ExperimentRunner
    merged = ExperimentRunner._deep_merge({"a": {"b": 1, "c": 2}, "d": 0}, {"a": {"b": 5}, "e": 1})
    assert merged == {"a": {"b": 5, "c": 2}, "d": 0, "e": 1}
