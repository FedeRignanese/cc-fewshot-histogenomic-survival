# =============================================================================
# same of EXp04 but with IBS boostrap raw values for 95% CI calculation
# =============================================================================
PROJECT="CAMEL_Exp04b"              # W&B project
EXP="Exp04b_full"                        # --basename (results go to .../<method>/<EXP>/...)
TASK="survival"
CFG_DIR="/camel_nki_uu_mount/CAMEL/src/camel/configs/Exp04"
ADAPT_CFG="${CFG_DIR}/Exp04_adapt_methods.yaml"           # MM, MM_Contrastive (and any model not listed below)
# One adaptation file per modality: identical recipes except `meta`, which reproduces the inner loop of that
# modality's MeL checkpoint (main_wandb.py stops if it does not match the checkpoint's training config)
declare -A ADAPT_CFG_BY_MODEL=(
  [RNA_only]="${CFG_DIR}/Exp04_adapt_methods_RNA.yaml"          # meta: K = 3, SGD 1e-3 (absurd-sweep-1)
  [WSI_only]="${CFG_DIR}/Exp04_adapt_methods_WSI.yaml"          # meta: K = 5, SGD 5e-3 (summer-sweep-4)
  [MM]="${CFG_DIR}/Exp04_adapt_methods.yaml"                    # meta: K = 3, SGD 5e-3 (scarlet-sweep-1)
  [MM_Contrastive]="${CFG_DIR}/Exp04_adapt_methods.yaml"        # meta: K = 3, SGD 5e-3 (good-sweep-4)
)
ADAPT_METHOD="full"
CKPT_EXP="Exp02"                   # experiment whose sweep checkpoints are tested
TARGETS=(TCGA-BRCA TCGA-LUAD TCGA-KIRC TCGA-HNSC TCGA-BLCA)
PARTITION="h200"                   # sbatch partition (passed on the command line: overrides everything else)

# One line per (model, learning method), fields separated by '|':
#   model | learning_method | base config (file in CFG_DIR) | checkpoint sweep run | extra main_wandb args
# checkpoint sweep run "-"  -> trained on the target episodes (--run_mode train_test, no --checkpoint_dir)
# otherwise                 -> --run_mode test with
#                              /camel_nki_uu_mount/results/experiments/FixedCohorts/<model>/<task>/<method>/<CKPT_EXP>/sweep/<run>/checkpoints
# extra args "-" = none. Comment a line out (#) to skip that run.
RUNS=(
  # "RNA_only       | direct   | Exp04_RNA_pretrain_direct.yaml                    | -                | -"
  # "RNA_only       | pretrain | Exp04_RNA_pretrain_direct.yaml                    | vague-sweep-19   | -"
  # "RNA_only       | meta     | Exp04_RNA_metaMIX_absurd-sweep-1_config.yaml      | absurd-sweep-1   | -"
  # "WSI_only       | direct   | Exp04_WSI_pretrain_direct.yaml                    | -                | -"
  # "WSI_only       | pretrain | Exp04_WSI_pretrain_direct.yaml                    | ethereal-sweep-5 | -"
  # "WSI_only       | meta     | Exp04_WSI_metaMIX_summer-sweep-4.yaml             | summer-sweep-4   | -"
  "MM             | direct   | Exp04_MM_best_pretrain_likely-sweep-3_config.yaml | -                | -"
  "MM             | pretrain | Exp04_MM_best_pretrain_likely-sweep-3_config.yaml | likely-sweep-3   | -"
  "MM             | meta     | Exp04_MM_best_metaMIX_scarlet-sweep-1_K3.yaml     | scarlet-sweep-1  | -"
  "MM_Contrastive | direct   | Exp04_MMcon_best_pretrain_glad-sweep-2.yaml       | -                | -"
  # "MM_Contrastive | pretrain | Exp04_MMcon_best_pretrain_glad-sweep-2.yaml       | glad-sweep-2     | -"
  # "MM_Contrastive | meta     | Exp04_MMcon_best_metaMIX_good-sweep-4.yaml        | good-sweep-4     | -"
)