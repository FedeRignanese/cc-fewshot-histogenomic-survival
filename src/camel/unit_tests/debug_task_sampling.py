import numpy as np
import pandas as pd
import torch

# adjust path depending on where you put this script
from camel.training.metatrainer_old import ReptileTrainer


def build_toy_index_df():
    """
    Build a tiny dataframe with:
      - 2 meta-train cohorts: A, B
      - 1 meta-test cohort:   C
    Each with a few patients and events.
    """
    rows = [
        # cohort A
        {"project_id": "BRCA", "patient_id": "A1", "event": 1},
        {"project_id": "BRCA", "patient_id": "A2", "event": 1},
        {"project_id": "BRCA", "patient_id": "A3", "event": 0},
        {"project_id": "BRCA", "patient_id": "A4", "event": 0},
        {"project_id": "BRCA", "patient_id": "A5", "event": 1},
        {"project_id": "BRCA", "patient_id": "A6", "event": 0},
        {"project_id": "BRCA", "patient_id": "A7", "event": 0},

        # cohort B
        {"project_id": "LUAD", "patient_id": "B1", "event": 1},
        {"project_id": "LUAD", "patient_id": "B2", "event": 0},
        {"project_id": "LUAD", "patient_id": "B3", "event": 0},
        {"project_id": "LUAD", "patient_id": "B4", "event": 1},
        {"project_id": "LUAD", "patient_id": "B5", "event": 0},
        {"project_id": "LUAD", "patient_id": "B6", "event": 0},

        # cohort C (meta-test)
        {"project_id": "GBM", "patient_id": "C1", "event": 1},
        {"project_id": "GBM", "patient_id": "C2", "event": 1},
        {"project_id": "GBM", "patient_id": "C3", "event": 0},
        {"project_id": "GBM", "patient_id": "C4", "event": 0},
        {"project_id": "GBM", "patient_id": "C5", "event": 0},
    ]
    df = pd.DataFrame(rows)
    return df


def make_minimal_cfg():
    """
    Minimal config dict so ReptileTrainer can be constructed.
    We don't actually use datasets or losses in this debug script,
    only the cohort lists, seed, and num_workers.
    """
    cfg = {
        "cohorts": {
            "meta_train": ["BRCA", "LUAD"],
            "meta_test": ["GBM"],
        },
        "train": {
            "num_workers": 0,
            "loss": {
                "margin": 1.0,
                "lambda_cos": 0.0,
                "eps": 1e-7,
            },
        },
        "experiment": {
            "seed": 19,
        },
    }
    return cfg


def inspect_task(trainer, index_df, patient_ids, label=""):
    """
    Print which cohort(s) and event counts are in this sampled task.
    """
    df_task = index_df[index_df["patient_id"].isin(patient_ids)].copy()
    # Just unique patients
    pats = df_task[["project_id", "patient_id", "event"]].drop_duplicates("patient_id")
    print(f"\n[{label}] Patients in task:")
    print(pats.to_string(index=False))

    # Show counts by event
    counts = pats["event"].value_counts().to_dict()
    print("  Event counts:", counts)


def debug_meta_train_sampling():
    print("\n=== META-TRAIN TASK SAMPLING (from cohorts A,B) ===")
    index_df = build_toy_index_df()
    cfg = make_minimal_cfg()

    trainer = ReptileTrainer(
        cfg=cfg,
        data_index_df=index_df,
        patient_col="patient_id",
        event_col="event",
        device=torch.device("cpu"),
        logger=None,
        rng=np.random.default_rng(cfg["experiment"]["seed"]),
    )

    # Sample a few tasks to see variety
    for i in range(3):
        task_ids = trainer.sample_task_stratified(
            index_df=index_df,
            patient_col="patient_id",
            event_col="event",
            n_patients=3,          # size of each task
            uncensored_ratio=0.4,  # ~40% events
            from_training_cohorts=True,
            test_cohort=None,
            max_tries=10,
        )
        inspect_task(trainer, index_df, task_ids, label=f"meta-train task {i+1}")
        print(f"  Sampled from cohort: {trainer._last_task_cohort}")
        print(f"  Task patient IDs   : {task_ids}")


def debug_meta_test_episode():
    print("\n=== META-TEST EPISODE SAMPLING (from cohort C) ===")
    index_df = build_toy_index_df()
    cfg = make_minimal_cfg()

    trainer = ReptileTrainer(
        cfg=cfg,
        data_index_df=index_df,
        patient_col="patient_id",
        event_col="event",
        device=torch.device("cpu"),
        logger=None,
        rng=np.random.default_rng(cfg["experiment"]["seed"] + 100),  # different stream
    )

    # One meta-test "episode": sample patients from cohort C and split into support/query
    task_ids = trainer.sample_task_stratified(
        index_df=index_df,
        patient_col="patient_id",
        event_col="event",
        n_patients=5,          # total patients in this episode
        uncensored_ratio=0.4,  # ~40% events
        from_training_cohorts=False,
        test_cohort="GBM",
        max_tries=10,
    )

    inspect_task(trainer, index_df, task_ids, label="meta-test initial task")
    print(f"  Sampled from cohort: {trainer._last_task_cohort}")
    print(f"  All episode patient IDs (support+query): {task_ids}")

    # Now split into support/query for few-shot eval
    support_ids, query_ids = trainer.stratified_support_query_split(
        sampled_ids=task_ids,
        index_df=index_df,
        k_support=2,   # 2-shot support
        rng=trainer.rng,
    )

    print("\nSupport set (few-shot):", support_ids)
    inspect_task(trainer, index_df, support_ids, label="support")
    print("\nQuery set (held-out):", query_ids)
    inspect_task(trainer, index_df, query_ids, label="query")


if __name__ == "__main__":
    debug_meta_train_sampling()
    debug_meta_test_episode()
