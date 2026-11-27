#!/usr/bin/env bash
# Bash port of run-weak-eval-combined.fish for the cluster (no fish, no git checkout).
#
# Weak-to-strong evaluator training, as described in the thesis:
#   1. Split the labelled FCR training data into x% (labelled) and the rest (treated
#      as unlabelled), keeping the tag distribution (split_file_ratio.py, seed 0).
#   2. Train a first evaluator on the x% split and label the rest.
#   3. Keep the most confident silver labels (default: top 75% per class).
#   4. Train a *new* evaluator from scratch on x% + filtered silver labels.
#
# Usage: run-weak-eval-combined.sh <ratio> [filter]   (run from evaluation/)
set -euo pipefail

ratio=$1
filter=${2:-alt_top_0.75}
run=f-$filter-r-$ratio
weak=data/weak/$run
output_dir=output/classifier
first_name=fcr-deberta-v3-xsmall-weak-$run-first
second_name=fcr-deberta-v3-xsmall-weak-$run-second

extra=()
if [[ ${DEBUG:-0} == 1 ]]; then
    extra=(--max_samples 30 --num_epochs 2)
fi

mkdir -p "$weak"
python scripts/split_file_ratio.py data/training/all_labelled.tagged.json "$weak" \
    --ratios "$ratio" --output-name training --seed 0
first=$(ls "$weak"/training_0.0-*.json)
second=$(ls "$weak"/training_*-1.0.json | grep -v "training_0.0-")

python src/evaluation/classifier.py \
    --config data/weak/fcr-valid-deberta-v3-xsmall-weak-first.yaml \
    --train_data_path "$first" \
    --infer_data_path "$second" \
    --output_path "$output_dir" \
    --output_name "$first_name" \
    "${extra[@]}"

python scripts/confidence_filter.py \
    "$output_dir/$first_name/inference_results.json" \
    "$weak/filtered.json" \
    --filter "$filter" --seed 0

jq -s add "$first" "$weak/filtered.json" >"$weak/filtered-combo.json"
echo ">>>>> Filtered data <<<<<"
echo "first: $(jq length "$first")"
echo "second: $(jq length "$second")"
echo "filtered: $(jq length "$weak/filtered.json")"
echo "filtered-combo: $(jq length "$weak/filtered-combo.json")"

# As in the fish script, --model_name makes the second stage a new model trained from
# scratch rather than a continuation of the first. Unlike 2024, the test set is
# scored here, so the agreement comes with per-item outputs.
python src/evaluation/classifier.py \
    --config data/weak/fcr-valid-deberta-v3-xsmall-weak-second.yaml \
    --model_name microsoft/deberta-v3-xsmall \
    --train_data_path "$weak/filtered-combo.json" \
    --do_test true --do_inference false \
    --output_path "$output_dir" \
    --output_name "$second_name" \
    "${extra[@]}"

# Keep the first-stage per-item outputs (small), drop its weights (large).
rm -f "$output_dir/$first_name"/*.safetensors "$output_dir/$first_name"/*.bin
