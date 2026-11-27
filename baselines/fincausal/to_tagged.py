#!/usr/bin/env python3
"""Convert NTUNLPL's pred.csv (final split: Trial = our dev) to our tagged JSON.

Rows are parsed exactly as the official FinCausal scorer does (split on ';', first four
fields), and aligned by position with our dev set (data/fincausal/dev.json, Trial in
the same order); the script checks that the texts agree. Output items have input, gold
(from our dev set) and output "[Cause] c [Relation] cause [Effect] e", so they can be
scored with chatgpt/metrics.py, the official scorer wrapper and the Full evaluator.

Usage: to_tagged.py PRED_CSV DEV_JSON OUT_JSON
"""

import json
import re
import sys
from pathlib import Path


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def main(pred_csv: Path, dev_json: Path, out: Path) -> None:
    lines = pred_csv.read_text(encoding="utf-8").splitlines()[1:]
    preds = []
    for line in lines:
        _, text, cause, effect = (line.split(";") + ["", "", ""])[:4]
        preds.append((text.strip(), cause.strip(), effect.strip()))
    dev = json.loads(dev_json.read_text())
    dev = dev["data"] if isinstance(dev, dict) else dev
    assert len(dev) == len(preds), (len(dev), len(preds))
    bad = [i for i, (d, p) in enumerate(zip(dev, preds)) if norm(d["context"]) != norm(p[0])]
    assert not bad, f"texts differ at {len(bad)} positions, first {bad[:5]}"
    items = [
        {
            "id": d.get("id", str(i)),
            "input": d["context"],
            "gold": d["answers"],
            "output": f"[Cause] {c} [Relation] cause [Effect] {e}",
        }
        for i, (d, (_, c, e)) in enumerate(zip(dev, preds))
    ]
    out.write_text(json.dumps(items, indent=1))
    print(f"{len(items)} items -> {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
