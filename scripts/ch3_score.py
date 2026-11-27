#!/usr/bin/env python3
"""Score RL/SFT per-item outputs for the chapter 3 tables.

For each result file (extract_train.py's eval_result*.json / ref_result.json, or
seq2seq.py's *_output.json), prints token P/R/F1/EM with chatgpt/metrics.py (the
thesis metric), Human Proximal (share of items the evaluator labels VALID, when the
file has `reward_label`) and "w/o EM" (HP - EM, as in the thesis tables).

With --fincausal, also runs the official FinCausal 2020 scorer
(self_critique/scripts/fincausal_eval.py), which the FinCausal rows use.

Usage (from the workspace root, needs scikit-learn and nltk):
    uv run --no-project --with scikit-learn --with nltk python -I \
        scripts/ch3_score.py [--fincausal] FILE...
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "chatgpt"))
from metrics import StructureFormat, calculate_metrics, parse_instance  # noqa: E402


def load(path: Path) -> list[dict]:
    """Normalise to dicts with input, output, gold and optional reward_label."""
    data = json.loads(path.read_text())
    rows = []
    for d in data:
        rows.append({
            "input": d.get("context", d.get("input", "")),
            "output": d.get("output", ""),
            "gold": d.get("answer", d.get("gold", "")),
            "reward_label": d.get("reward_label"),
        })
    return rows


def token_metrics(rows: list[dict]) -> dict[str, float]:
    preds, refs = [], []
    for i, r in enumerate(rows):
        _, rel = parse_instance(r["gold"], StructureFormat.TAGS)
        preds.append({"id": str(i), "prediction_text": r["output"]})
        refs.append({"id": str(i), "answers": r["gold"], "question_type": rel, "context": ""})
    m = calculate_metrics(preds, refs, StructureFormat.TAGS)
    return {k: 100 * m[k] for k in ("precision", "recall", "f1", "em")}


def fincausal_metrics(rows: list[dict]) -> dict[str, float]:
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump([{k: r[k] for k in ("input", "output", "gold")} for r in rows], f)
    out = subprocess.run(
        [sys.executable, "-I", str(ROOT / "self_critique/scripts/fincausal_eval.py"), f.name],
        capture_output=True, text=True, check=True,
    ).stdout
    vals = {}
    for line in out.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            try:
                vals[k.strip().lower()] = 100 * float(v)
            except ValueError:
                pass
    return {
        "precision": vals.get("precision", float("nan")),
        "recall": vals.get("recall", float("nan")),
        "f1": vals.get("f1", float("nan")),
        "em": vals.get("exactmatch", float("nan")),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--fincausal", action="store_true")
    args = ap.parse_args()
    for path in args.files:
        rows = load(path)
        m = fincausal_metrics(rows) if args.fincausal else token_metrics(rows)
        labels = [r["reward_label"] for r in rows if r["reward_label"] is not None]
        hp = 100 * sum(lb == "VALID" for lb in labels) / len(labels) if labels else None
        line = (f"{path}: n={len(rows)} P {m['precision']:.2f} R {m['recall']:.2f} "
                f"F1 {m['f1']:.2f} EM {m['em']:.2f}")
        if hp is not None:
            line += f" HP {hp:.2f} w/oEM {hp - m['em']:.2f}"
        print(line + (" [FinCausal scorer]" if args.fincausal else ""))


if __name__ == "__main__":
    main()
