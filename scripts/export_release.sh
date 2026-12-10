#!/bin/bash
# =============================================================================
# Copy the 8 source-trained checkpoints used in the paper into a release folder
# (for upload to Zenodo) and verify them against the sha256 recorded at audit time.
# Read-only on the results folder: files are copied, never moved or modified.
#
#   bash scripts/export_release.sh [RESULTS_DIR] [OUT_DIR]
#
# Output layout (one checkpoint per folder, so it can be passed as --checkpoint_dir):
#   OUT_DIR/<model>/<learning_method>/<sweep_run>/checkpoints/<file>.pt
#   OUT_DIR/SHA256SUMS
# =============================================================================
set -euo pipefail
RES="${1:-/storage/DSH/projects/camel_nki_uu/results/experiments/FixedCohorts}"
OUT="${2:-release/cc-fewshot-histogenomic-survival_models}"
CKPT_EXP="Exp02"     # experiment whose sweep checkpoints are evaluated in Exp04b / Exp05

# model | learning_method | sweep run | checkpoint file | sha256
CKPTS=(
  "RNA_only       | pretrain | vague-sweep-19   | model_best_epoch6.pt  | 1038344a88eb65364c822602cf09e04005ffe668cf0cb93a868442e12c643e99"
  "RNA_only       | meta     | absurd-sweep-1   | mt_model_best_it71.pt | c695d8f2b72385ae809efded3ce11227f3d3c179123fe3bbfa8004a93390042d"
  "WSI_only       | pretrain | ethereal-sweep-5 | model_best_epoch6.pt  | 6679156362d0737a7d8475d29d55583b9de07a03a0e88f5875e8b4822d4817fa"
  "WSI_only       | meta     | summer-sweep-4   | mt_model_best_it27.pt | 91dbfc8969b7a71679aae200223261d63054bddd7edba51539919c8e6307b176"
  "MM             | pretrain | likely-sweep-3   | model_best_epoch27.pt | b5b397f9cbaf4c5062f677d69e60533042a50bb53b2323a6722c67903e33aef5"
  "MM             | meta     | scarlet-sweep-1  | mt_model_best_it13.pt | 773e2530ebe28017d7e9d4652f9a8b1815c0ecdf4868b3fae8ac892797901dc6"
  "MM_Contrastive | pretrain | glad-sweep-2     | model_best_epoch30.pt | ffdac51eeb0ac0b2d8037e0dfa1edc2355e035c41c5a931e1c2a9ff077bd26d3"
  "MM_Contrastive | meta     | good-sweep-4     | mt_model_best_it21.pt | 8410aca50eca743737d2e70c33c1b5d09aed0c1313130be44afbed6be6c92acd"
)

mkdir -p "$OUT"
: > "$OUT/SHA256SUMS"
for line in "${CKPTS[@]}"; do
    IFS='|' read -r model method run file sha <<< "$line"
    model=$(echo $model); method=$(echo $method); run=$(echo $run); file=$(echo $file); sha=$(echo $sha)
    rel="$model/$method/$run/checkpoints/$file"
    mkdir -p "$OUT/$(dirname "$rel")"
    cp -n "$RES/$model/survival/$method/$CKPT_EXP/sweep/$run/checkpoints/$file" "$OUT/$rel"
    echo "$sha  $rel" >> "$OUT/SHA256SUMS"
done

(cd "$OUT" && sha256sum -c SHA256SUMS)
du -sh "$OUT"
echo "Next: (cd $(dirname "$OUT") && zip -r cc-fewshot-histogenomic-survival_models.zip $(basename "$OUT")) and upload the zip to Zenodo."
