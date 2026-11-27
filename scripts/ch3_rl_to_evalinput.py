#!/usr/bin/env python3
"""Convert extract_train.py per-item results to evaluator (classifier.py) input.

The evaluator's COMBINED prompt pairs "input\\ngold" with the candidate output, which
is the same pair the RL reward model scores, so rescoring with the reward model
reproduces the run's own labels. `valid` is a placeholder: classifier.py requires a
label key even for inference.

Also accepts tagged files with input/gold keys (sequence_labelling's
convert_sequence_output_to_tag.py output), for the seq-tag baseline rows.

Usage: ch3_rl_to_evalinput.py RL_RESULT_JSON OUT_JSON
"""

import json
import sys
from pathlib import Path

src, dst = map(Path, sys.argv[1:3])
rows = json.loads(src.read_text())
out = [
    {
        "id": r.get("id", str(i)),  # seq2seq.py's SFT outputs have no id
        "input": r.get("context", r.get("input")),
        "gold": r.get("answer", r.get("gold")),
        "output": r["output"],
        "valid": False,
    }
    for i, r in enumerate(rows)
]
dst.parent.mkdir(parents=True, exist_ok=True)
dst.write_text(json.dumps(out))
print(f"{len(out)} items -> {dst}")
