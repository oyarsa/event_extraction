#!/usr/bin/env bash
# Train + predict + score one split with the NTUNLPL code (Kao et al. 2020), using the
# paper's settings for their submitted system "BERT + BIO + Viterbi" (eval_bio):
# bert-base-cased, max length 350, batch size 4, 4 epochs, lr 5e-5, no POS features.
#
# SPLIT=cv0..cv4: 5-fold self-evaluation (paper Table 1, BIO/Viterbi: F1 0.875,
#   EM 0.708). Their code as released, including the transition matrix hard-coded from
#   their full training data.
# SPLIT=final: train on Practice, predict Trial (= our dev). The Viterbi transition
#   matrix is recomputed from this split's training tags with their formula
#   (data/cnt_initial_trans_matix/cnt_trans_matrix.py), so no dev labels are used.
#
# Run from the workspace root: baselines/fincausal/run_ntunlpl.sh SPLIT
set -euo pipefail

SPLIT=$1
ROOT=${NTUNLPL_ROOT:-/scratch/users/$USER/fleche/event_extraction-ch3/ntunlpl}
PY="$ROOT/venv/bin/python"
export STANZA_RESOURCES_DIR="$ROOT/stanza"
export NLTK_DATA="$ROOT/nltk_data"  # punkt, for task2_evaluate.py
SPLITS=baselines/fincausal/splits
RUN=baselines/fincausal/runs/$SPLIT

rm -rf "$RUN"
mkdir -p "$RUN"
cp -r "$ROOT/src/." "$RUN/"
rm -rf "$RUN/.git" "$RUN/data"
cp -r "$SPLITS/$SPLIT/data" "$RUN/data"
cd "$RUN"

"$PY" preprocess.py data/train.csv train
"$PY" preprocess.py data/test.csv test
cat data/train.txt data/test.txt | cut -d " " -f 2 | grep -v "^$" | sort | uniq > data/pos_tags.txt
printf '%s\n' _ B-C I-C B-E I-E > data/labels.txt

if [ "$SPLIT" = final ]; then
    "$PY" - <<'EOF'
import re
import numpy as np

label2id = {"_": 0, "B-C": 1, "I-C": 2, "B-E": 3, "I-E": 4}
seqs, cur = [], []
for line in open("data/train.txt", encoding="utf-8"):
    parts = line.split()
    if not parts:
        if cur:
            seqs.append(cur)
        cur = []
        continue
    cur.append(label2id[parts[-1]])
if cur:
    seqs.append(cur)
cnt = np.zeros((5, 5))
for s in seqs:
    for a, b in zip(s, s[1:]):
        cnt[a, b] += 1
with np.errstate(divide="ignore"):
    trans = np.log((cnt.T / cnt.sum(1)).T)  # their formula


def fmt(x):
    return '-float("Inf")' if np.isneginf(x) else f"{x:.4e}"


rows = ",\n            ".join("[" + ", ".join(fmt(x) for x in r) + "]" for r in trans)
path = "transformers/modeling_bert.py"
src = open(path, encoding="utf-8").read()
new, n = re.subn(
    r"self\.transition_\.data = torch\.Tensor\(\[.*?\]\)\n",
    "self.transition_.data = torch.Tensor([\n            " + rows + "])\n",
    src,
    count=1,
    flags=re.S,
)
assert n == 1, "transition matrix literal not found"
open(path, "w", encoding="utf-8").write(new)
print("Transition matrix recomputed from data/train.txt:\n", trans)
EOF
fi

CUDA_VISIBLE_DEVICES=0 "$PY" run.py \
    --data_dir data \
    --labels data/labels.txt \
    --model_name_or_path "$ROOT/bert-base-cased" \
    --output_dir out \
    --max_seq_length 350 \
    --num_train_epochs 4 \
    --per_gpu_train_batch_size 4 \
    --learning_rate 5e-5 \
    --save_steps 1000000 \
    --seed 1 \
    --do_train \
    --do_predict

"$PY" submission.py out/test_predictions.txt data/test.csv pred.csv
"$PY" task2_evaluate.py from-file --ref_file data/test_gold.csv pred.csv scores.txt
cat scores.txt

# Keep predictions, scores and logs; drop weights except for the final model.
if [ "$SPLIT" != final ]; then
    rm -f out/pytorch_model.bin
fi
rm -rf out/checkpoint-* data/cached_*
