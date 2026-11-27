"""Score SCITE-baseline predictions with our token P/R/F1/EM on our 191 SCITE items.

Each prediction becomes our tagged format using the *first* predicted triplet (the
same first-pair rule our conversion applies to the gold).

Usage: python score_ours.py PRED_DIR OUR_DEV_JSON EVENT_EXTRACTION_REPO OUT_DIR
"""

import html
import json
import re
import sys
from pathlib import Path

import numpy as np

pred_dir, dev_path, repo, out_dir = map(Path, sys.argv[1:5])
sys.path.insert(0, str(repo / "chatgpt"))
from metrics import StructureFormat, calculate_metrics, parse_instance  # noqa: E402

norm = lambda s: re.sub(r"[^a-z0-9]", "", re.sub(r"</?e\d+>", "", html.unescape(s or "")).lower())  # noqa: E731
dev = json.load(open(dev_path))
out_dir.mkdir(parents=True, exist_ok=True)

summary = {}
for pf in sorted(pred_dir.glob("pred_*_ws1.json")):
    preds = json.load(open(pf))
    by_sent = {}
    for p in preds:
        by_sent[norm(" ".join(p["words"]))] = p
    rows, n_multi, n_none = [], 0, 0
    for item in dev:
        # match on the raw sentence text with tags/punctuation stripped
        key = None
        p = None
        for cand in (norm(item["context"]),):
            p = by_sent.get(cand)
        if p is None:
            # fall back: compare without parenthesised content (SCITE's delete())
            p = by_sent.get(norm(re.sub(r"\((.*?)\)", "", item["context"])))
        assert p is not None, item["context"]
        if p["pred"] == 0 or not p["pred"]:
            out = ""
            n_none += 1
        else:
            if len(p["pred"]) > 1:
                n_multi += 1
            c, e = p["pred"][0]
            out = f"[Cause] {' '.join(c)} [Relation] cause [Effect] {' '.join(e)}"
        rows.append({"id": item["id"], "input": item["context"], "output": out, "gold": item["answers"], "scite_all_triplets": p["pred"]})
    P, R = [], []
    for i, r in enumerate(rows):
        _, rel = parse_instance(r["gold"], StructureFormat.TAGS)
        P.append({"id": str(i), "prediction_text": r["output"]})
        R.append({"id": str(i), "answers": r["gold"], "question_type": rel, "context": ""})
    m = calculate_metrics(P, R, StructureFormat.TAGS)
    seed = pf.stem.split("_")[1]
    summary[seed] = {**{k: m[k] for k in ("precision", "recall", "f1", "em")}, "n": len(rows), "multi_triplet_preds": n_multi, "no_pred": n_none}
    json.dump(rows, open(out_dir / f"scite_baseline_seed{seed}.json", "w"), indent=1)
    print(seed, {k: (round(v * 100, 2) if isinstance(v, float) else v) for k, v in summary[seed].items()})

arr = {k: np.array([s[k] for s in summary.values()]) * 100 for k in ("precision", "recall", "f1", "em")}
print("MEAN±STD over seeds:", {k: f"{v.mean():.2f}±{v.std():.2f}" for k, v in arr.items()})
json.dump(summary, open(out_dir / "summary_our_metric.json", "w"), indent=2)
