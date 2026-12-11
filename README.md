# Learning to Transfer or to Adapt? Zero- and Few-Shot Cross-Cancer Survival Prediction from Histology and Transcriptomics

Federica Rignanese, Marco Chierici, Giuseppe Jurman, Wilson Silva — *under review at MIDL 2027*
<!-- TODO: OpenReview / PMLR link -->

This repository contains the code and trained models for a controlled comparison of **direct learning (DL)**,
**supervised pretraining + fine-tuning (PFL)** and **Reptile meta-learning (MeL)** for zero- and few-shot survival
prediction on an unseen cancer type, from histopathology whole-slide images (WSI), RNA-seq, and their combination.
Models are trained on nine TCGA source cohorts, with model selection on source data only, and evaluated on five
held-out target cohorts before adaptation (zero-shot) and after adaptation on 20 labelled target patients.

## Overview

- **Models.** An attention-based MIL (ABMIL) encoder aggregates CONCH v1.5 patch embeddings of each WSI; an MLP
  encodes the log2(CPM + 1) expression profile. The multimodal model (MM) concatenates the two representations and
  a prediction head outputs a scalar log-risk. Unimodal models (WSI-only, RNA-only) use one encoder.
  Training objective: negative Cox partial log-likelihood, plus an optional cosine-margin contrastive term between
  matched WSI and RNA embeddings (MM-contrastive, λ = 0.1).
- **Learning strategies** (how the initialization θ₀ is obtained):
  DL — random initialization, trained on the support set only;
  PFL — pretraining on the pooled source cohorts with early stopping on a source validation split;
  MeL — Reptile on mixed-cohort source episodes (20 patients, 30 % uncensored).
- **Adaptation protocols** (paper Table 1): **Head** (head only, Adam), **Full** (all parameters, Adam),
  **K-step** (all parameters, k SGD steps with the Reptile inner-loop settings; applied to PFL and MeL).
- **Evaluation.** For each target: 5 stratified 80/20 patient-level splits × 10 support sets of n = 20 patients
  (ρ = 0.3 uncensored). Slide-level Harrell's C-index and IPCW integrated Brier score (IBS); zero-shot and adapted
  models are scored on the same test patients; 95 % CIs from a paired patient-level bootstrap (B = 500).
- **Transferability diagnostics.** Domain separability, prognostic alignment and in-domain discrimination computed
  on the learned representations, related to zero-shot C-index.

## Repository layout

```
src/
  main_wandb.py                 train (sweep / train_test) or evaluate (test) one model x strategy x target
  learning_curves.py            C-index / IBS vs. support-set size n and uncensored fraction ρ
  camel/                        Python package (internal name)
    data/                       00-05: TCGA download, clinical / RNA-seq processing, WSI paths, modality matching
    dataset/                    slide- and patient-level multimodal datasets, episode samplers
    mymodels/                   RNA MLP encoder, ABMIL WSI encoder (MIL-Lab), fusion and survival head
    training/                   PFL, Reptile (MeL), adaptation protocols, Cox / contrastive losses, paired bootstrap
    shift_embeddings/           transferability diagnostics, result tables, paper figures (paper_figures.py)
    configs/                    YAML configs (see "Reproducing the paper")
    unit_tests/                 pytest tests
scripts/
  data_download/, wsi_feat_extr/  TCGA download and TRIDENT feature extraction (SLURM)
  run_experiments/survival/run/   submit.sh + experiments/*.sh: one SLURM job array per experiment
  extract_shift_embeds.sh         patient-level embeddings for the transferability diagnostics
notebooks/                        result tables and figures (results_story.ipynb, domain_shift_representations.ipynb)
```

## Installation

Tested with Python 3.10, PyTorch 2.2.1 (CUDA 12.1), Ubuntu, NVIDIA H200 / L40S GPUs.
Results were produced in a container built from `pytorch/pytorch:2.2.1-cuda12.1-cudnn8-runtime` (Docker Hub)
with the packages in `requirements-lock.txt`.

```bash
git clone https://github.com/FedeRignanese/cc-fewshot-histogenomic-survival.git cc-fewshot-histogenomic-survival && cd cc-fewshot-histogenomic-survival
conda create -n cc-fewshot-histogenomic-survival python=3.10 -y && conda activate cc-fewshot-histogenomic-survival
pip install torch==2.2.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt          # direct dependencies, pinned (exact environment: requirements-lock.txt)

# ABMIL WSI encoder (MIL-Lab, commit used for the paper)
git clone https://github.com/mahmoodlab/MIL-Lab.git ../MIL-Lab
git -C ../MIL-Lab checkout 52b3b0e38aceeb23c46ccbd050b04e55197d030a
export PYTHONPATH="$PWD/src:$PWD/../MIL-Lab"
```

Check the installation: `pytest -q src/camel/unit_tests`

## Data

All data are public (TCGA). 14 cohorts, 5,135 patients, 5,748 diagnostic slides (paper Table 2).

| | Cohorts |
|---|---|
| **Source** (training) | LUSC, COAD, LIHC, STAD, KIRP, SARC, CESC, SKCM, OV |
| **Target** (held out, one at a time) | BRCA, KIRC, LUAD, HNSC, BLCA |

| Modality | Source | Processing (paper Section 3.1) |
|---|---|---|
| Overall survival + clinical | UCSC Xena | `src/camel/data/00_xena_download.py`, `02_process_clinical.py` |
| RNA-seq | UCSC Xena | `03_process_rna.py`: log2(CPM + 1); genes with CPM > 1 in < 20 % of samples removed per cohort; genes kept in every cohort; 13,204 genes |
| Diagnostic WSIs | GDC (`gdc-client`, `scripts/data_download/`) | [TRIDENT](https://github.com/mahmoodlab/TRIDENT): 512 × 512 px patches at 20×, CONCH v1.5 features (`scripts/wsi_feat_extr/`) |

CONCH v1.5 is gated on Hugging Face: request access to
[MahmoodLab/conchv1_5](https://huggingface.co/MahmoodLab/conchv1_5) before feature extraction.

Pipeline: `00_xena_download.py` → `01_move_wsi_svs.py` → `02_process_clinical.py` → `03_process_rna.py` →
TRIDENT feature extraction → `04_collect_wsi_embeds_paths.py` → `05_match_modalities.py`
(output: one table of patients with both modalities and valid survival data).

### Patient-level splits

`splits/` lists, as TCGA patient barcodes, every patient included (`cohort_patients.csv`), the source
train/validation split (`source_split.csv`), the five target train/test splits (`target_splits.csv`) and every
support set (`support_sets.csv`: n = 20, ρ = 0.3, and both learning-curve grids). They are generated with the
seeds and sampling code of the experiments by `scripts/export_splits.py`, which also checks them against the
patient IDs stored by each run; `hashes.csv` matches the `split_hash` / `episodes_hash` columns of the
learning-curve tables. Survival times and events are not included: obtain them from UCSC Xena.
To regenerate and verify them: `sbatch scripts/export_splits.sh` (CPU only, a few minutes).

### Paths

Configs and scripts use the two container mount points of our cluster:
`/camel_nki_uu_mount` (project folder: code, `data/`, `results/`) and `/mnt_md0_data` (fast local disk).
To run elsewhere, either mount your folders at the same paths, or edit the three keys in the `data:` block of
`src/camel/configs/base.yaml` (`slid_index_path`, `rna.master_df`, `wsi.master_paths_df`) and pass your own
`--output_dir`.

## Trained models

The eight source-trained models (PFL and MeL for each representation) are on Zenodo: [10.5281/zenodo.25062219](https://doi.org/10.5281/zenodo.25062219)
(`cc-fewshot-histogenomic-survival_models.zip`, 824 MB). Each folder holds one checkpoint and can be passed directly as `--checkpoint_dir`.
DL models are trained on each support set and are not released.

| Representation | Strategy | Folder |
|---|---|---|
| RNA-only | PFL | `RNA_only/pretrain/vague-sweep-19/checkpoints/` |
| RNA-only | MeL | `RNA_only/meta/absurd-sweep-1/checkpoints/` |
| WSI-only | PFL | `WSI_only/pretrain/ethereal-sweep-5/checkpoints/` |
| WSI-only | MeL | `WSI_only/meta/summer-sweep-4/checkpoints/` |
| MM | PFL | `MM/pretrain/likely-sweep-3/checkpoints/` |
| MM | MeL | `MM/meta/scarlet-sweep-1/checkpoints/` |
| MM-contrastive | PFL | `MM_Contrastive/pretrain/glad-sweep-2/checkpoints/` |
| MM-contrastive | MeL | `MM_Contrastive/meta/good-sweep-4/checkpoints/` |

Verify the download with `sha256sum -c SHA256SUMS`. Each `.pt` stores `model_state_dict` and the training config.

## Reproducing the paper

Naming in the code: `direct` = DL, `pretrain` = PFL, `meta` = MeL; adaptation `head` = Head, `full` = Full,
`meta` = K-step; `MM_Contrastive` = MM-contrastive.

Weights & Biases is used for logging. Without an account, run with `export WANDB_MODE=offline`
(logs are written locally to `wandb/`). The hyperparameter sweeps (step 1) need an online account.

| Paper | What | Code |
|---|---|---|
| Sec. 3.3, Table 4 | Source-only model selection | Exp02 sweeps, `src/camel/configs/Exp02/<model>/sweep/` |
| Table 3, Fig. 1, Tables 5, 6, 8 | Zero-shot + Head / Full / K-step adaptation, n = 20, ρ = 0.3 | `experiments/Exp04b.sh`, `Exp04b_full.sh`, `Exp04b_meta.sh` |
| Fig. 2, Table 7 | Learning curves (Full and K-step vs. n, ρ) | `src/learning_curves.py` |
| Appendix B.1 | Contrastive ablation | `MM_Contrastive` lines of the Exp04b experiments |
| Sec. 2.4, Table 9, Appendix B.5 | Transferability diagnostics | `scripts/extract_shift_embeds.sh`, `src/camel/shift_embeddings/` |
| Figures and tables | | `notebooks/results_story.ipynb`, `src/camel/shift_embeddings/paper_figures.py` |

**1. Source training and model selection.** Staged grid search on a source-only validation split (15 % of pooled
source patients), maximizing the C-index; one W&B sweep per representation × strategy (sweep grids in
`src/camel/configs/Exp02/<model>/sweep/`). The source cohorts are fixed, so a model trained once serves all five
targets; `--target_cohort` is required by the config generator but no target data are used in this step.

```bash
python src/main_wandb.py --project_name Exp02 --run_mode sweep --task survival \
  --model MM --learning_method pretrain --basename Exp02 --target_cohort TCGA-BRCA \
  --base_config_path src/camel/configs/Exp02/base.yaml \
  --sweep_config src/camel/configs/Exp02/MM/sweep/sweep_config_pretrain_MULTI.yaml \
  --n_parallel 1 --output_dir results/MM/survival/pretrain
```

The selected configuration of each sweep is provided as a ready-to-run config,
`src/camel/configs/Exp04/Exp04_*_<run>.yaml`. To retrain a released model without the sweep, use
`--run_mode train --base_config_path <that config>` (no `--sweep_config`); retrained weights can differ slightly
from the released ones because of non-deterministic GPU kernels.

**2. Zero-shot and few-shot adaptation (n = 20, ρ = 0.3).** One experiment file per adaptation protocol; each test
run scores the zero-shot model and the adapted models on the same test patients. On SLURM:

```bash
cd scripts/run_experiments/survival/run
./submit.sh experiments/Exp04b.sh --dry-run      # Head; list the jobs without submitting
./submit.sh experiments/Exp04b.sh                # Head
./submit.sh experiments/Exp04b_full.sh           # Full
./submit.sh experiments/Exp04b_meta.sh           # K-step
```

A single run without SLURM (MM-PFL, target BRCA, Head adaptation, released checkpoint):

```bash
python src/main_wandb.py --project_name Exp04b --run_mode test --task survival \
  --model MM --learning_method pretrain --basename Exp04b --target_cohort TCGA-BRCA \
  --base_config_path src/camel/configs/Exp04/Exp04_MM_best_pretrain_likely-sweep-3_config.yaml \
  --adapt_config src/camel/configs/Exp04/Exp04_adapt_methods.yaml --adapt_method head \
  --checkpoint_dir cc-fewshot-histogenomic-survival_models/MM/pretrain/likely-sweep-3/checkpoints \
  --n_parallel 1 --output_dir results/MM/survival/pretrain
```

DL: `--learning_method direct --run_mode train_test` without `--checkpoint_dir`.

**3. Learning curves (Fig. 2, Table 7).** RNA, WSI and MM models, same target splits as step 2. Two grids:
`learning_curves_full.yaml` (Full fine-tuning; DL, PFL, MeL; n ∈ {8, 16, 32, 64, 128} × ρ ∈ {natural, 0.1, 0.3,
0.5, 0.7}) and `learning_curves_meta.yaml` (K-step; PFL, MeL; n ∈ {8, 32, 128}, ρ = 0.3), both in
`src/camel/configs/Exp04_LearningCurves/`. Cells already computed are skipped, so runs can be resumed. On SLURM:

```bash
LC_GRID=full bash scripts/run_experiments/survival/learning_curves/submit_learning_curves.sh   # Full
LC_GRID=meta bash scripts/run_experiments/survival/learning_curves/submit_learning_curves.sh   # K-step
LC_MODE=collect sbatch scripts/run_experiments/survival/learning_curves/run_learning_curves.sh  # tables
```

Without SLURM (one model × strategy × target; omit the filters to run the whole grid):

```bash
G=src/camel/configs/Exp04_LearningCurves
python src/learning_curves.py run --grid $G/learning_curves_full.yaml --models MM --strategies pretrain --targets TCGA-BRCA
python src/learning_curves.py run --grid $G/learning_curves_meta.yaml --models MM --strategies pretrain --targets TCGA-BRCA
python src/learning_curves.py collect --grid $G/learning_curves_full.yaml      # tables for both grids (shared output_dir)
```

**4. Transferability diagnostics.** `scripts/extract_shift_embeds.sh` extracts patient-level embeddings of every
source-trained model (layers in `src/camel/configs/shift_extract.yaml`); the diagnostics are computed by
`src/camel/shift_embeddings/` (`shift_metrics.py`, `run_shift_full.py`) and summarized in
`notebooks/domain_shift_representations.ipynb`.

**5. Tables and figures.** `notebooks/results_story.ipynb` builds the result tables, bootstrap confidence intervals
and risk-stratification analyses, and calls `paper_figures.py` (`fig1_adaptation`, `fig2_learning_curves`).

Seeds are fixed in the configs (`experiment.seed`). Target splits and support sets are generated by seeded samplers,
so all models, strategies and adaptation protocols are evaluated on the same test patients and support sets.

**Compute.** One GPU per run (NVIDIA H200 or L40S), 12 CPU cores, 80 GB RAM. Indicative wall-clock times from
our W&B logs:

| Step | RNA-only | WSI-only | MM |
|---|---|---|---|
| Source training, PFL (one configuration) | ~0.7 h | ~0.3 h | ~1 h |
| Source training, MeL (one configuration) | ~10–40 h | ~5–9 h | ~14 h |
| Zero-shot + adaptation, one target (Head / Full) | ~13 min | ~1.2 h | ~2.2 h |
| Zero-shot + adaptation, one target (K-step) | ~12 min | ~35 min | ~1.5 h |

The full adaptation experiment (all models × strategies × protocols × 5 targets, 160 runs) took about 216 GPU-hours.

## Citation

```bibtex
@inproceedings{rignanese2027transfer,
  title     = {Learning to Transfer or to Adapt? Zero- and Few-Shot Cross-Cancer Survival Prediction
               from Histology and Transcriptomics},
  author    = {Rignanese, Federica and Chierici, Marco and Jurman, Giuseppe and Silva, Wilson},
  booktitle = {Medical Imaging with Deep Learning (MIDL)},
  year      = {2027},
  note      = {Under review}
}
```

## License

Code: MIT (see `LICENSE`). TCGA data are subject to the
[NIH GDC data use policies](https://gdc.cancer.gov/access-data/data-access-processes-and-tools);
CONCH v1.5, TRIDENT and MIL-Lab are subject to their own licenses.
