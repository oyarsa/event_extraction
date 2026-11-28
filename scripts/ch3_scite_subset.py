#!/usr/bin/env python3
"""Random 25% of the SCITE training set, for the RL headroom analysis.

The main SCITE SFT (~96 F1) leaves the reward almost nothing to improve: 95% of RL
samples are already VALID. To test whether RL helps when SFT has headroom, SFT and RL
are both trained on this subset only (the Full-evaluator reward reads the gold answer,
so RL on the full set would see labels the subset SFT didn't). Fraction and seed were
fixed before any run.

Usage (workspace root): ch3_scite_subset.py
"""

import json
import random
from pathlib import Path

FRACTION = 0.25
SEED = 0


def main() -> None:
    src = Path("data/scite/train.json")
    data = json.loads(src.read_text())
    items = data["data"] if isinstance(data, dict) else data
    k = round(len(items) * FRACTION)
    idx = sorted(random.Random(SEED).sample(range(len(items)), k))
    subset = [items[i] for i in idx]
    out = src.with_name("train_q25.json")
    out.write_text(json.dumps({"data": subset} if isinstance(data, dict) else subset, indent=2))
    print(f"{len(subset)} of {len(items)} items -> {out}")


if __name__ == "__main__":
    main()
