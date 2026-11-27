#!/usr/bin/env python3
"""Paired approximate-randomisation tests between two systems' per-item outputs.

Metrics (the thesis ones):
- F1: token F1 from chatgpt/metrics.py. It is corpus-level (token counts summed over
  items, per Cause/Effect, then macro-averaged), so each shuffle recomputes it from
  per-item counts rather than averaging per-item F1.
- EM: mean over items of the Cause/Effect exact-match average (decomposes per item).
- HP: share of items the Full evaluator labels VALID.
- With --fincausal, also F1o / EMo: the official FinCausal scorer as used for the
  thesis FinCausal rows (self_critique/scripts/fincausal_eval.py: weighted token-label
  F1 over -, C, E pooled over items; exact match of all token labels).

Approximate randomisation (Noreen 1989; Yeh 2000): for R shuffles, swap the two
systems' outputs on each item with probability 0.5 and recompute the metric
difference; p = (1 + #{|d_shuffled| >= |d_observed|}) / (R + 1), two-sided. All
metrics use the same shuffles.

Items are paired by position: every system's dev file is in the dev split's order,
and the script checks that the normalised inputs agree at every position. Each system
is scored against its own gold, exactly as its table row is: the seq-tag baselines'
gold is the same annotation after BIO conversion and detokenisation. Scoring them
against the original text instead penalises detokenised spacing ("$ 3.9" vs "$3.9")
under the whitespace-token metric (FinCausal seq-tag EM 63.42 -> 56.71 with only 6
spans actually different), which is an artefact, not a model difference.

A system is given as NAME=FILE[:LABELS]. FILE has per-item input/output/gold (or
context/output/answer). HP labels come from LABELS if given, a classifier
inference_results.json matched by normalised
(input, output) (local and cluster NLTK versions detokenise quotes differently),
else from FILE's `reward_label` (RL results). Weak-reward RL files must be given
LABELS: their reward_label comes from their own weak evaluator, not the Full one.

Usage:
  ch3_paired_tests.py [--shuffles 10000] [--seed 0] [--json] NAME_A=SYS_A NAME_B=SYS_B
"""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "chatgpt"))
from metrics import StructureFormat, get_tokens, parse_instance  # noqa: E402

sys.path.insert(0, str(ROOT / "self_critique/scripts"))
import fincausal_eval as fe  # noqa: E402  (official FinCausal scorer, JSON wrapper)

FC_CLASSES = ("-", "C", "E")

KINDS = ("Cause", "Effect")


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def load_system(spec: str) -> list[dict]:
    file, _, labels_file = spec.partition(":")
    rows = json.loads(Path(file).read_text())
    labels: dict[tuple[str, str], list[bool]] = defaultdict(list)
    if labels_file:
        for r in json.loads(Path(labels_file).read_text()):
            labels[(norm(r["input"]), norm(r["output"]))].append(bool(r["valid"]))
    items = []
    for r in rows:
        inp = r.get("context", r.get("input", ""))
        out = r.get("output", "")
        if labels_file:  # takes precedence: weak-reward RL files carry weak labels
            hp = labels[(norm(inp), norm(out))].pop(0)
        elif "reward_label" in r:
            hp = r["reward_label"] == "VALID"
        else:
            hp = None
        gold = r.get("answer", r.get("gold", ""))
        items.append({"input": inp, "output": out, "gold": gold, "hp": hp})
    return items


def item_counts(output: str, gold: str) -> np.ndarray:
    """Per kind: pred_len, gold_len, common, equal (as in compute_extraction_metrics)."""
    pred, _ = parse_instance(output, StructureFormat.TAGS)
    ref, _ = parse_instance(gold, StructureFormat.TAGS)
    out = []
    for kind in KINDS:
        p = get_tokens(" ".join(pred[kind]))
        g = get_tokens(" ".join(ref[kind]))
        out += [len(p), len(g), sum((Counter(p) & Counter(g)).values()), int(p == g)]
    return np.array(out, dtype=float)


def fc_counts(text: str, output: str, gold: str) -> np.ndarray:
    """Official FinCausal scorer, per item: tp/fp/fn per class (-, C, E) + exact match.

    Mirrors fincausal_eval.evaluate_files: each item scored on its own (the JSON
    wrapper gives items plain indices, so no multi-relation pooling); weighted
    P/R/F1 over -, C, E pooled over all tokens; EM = all token labels equal."""
    gc, ge = fe.parse_instance(gold)
    pc, pe = fe.parse_instance(output)
    g = fe.encode_causal_tokens(text, gc, ge)
    p = fe.encode_causal_tokens(text, pc, pe)
    out = []
    for c in FC_CLASSES:
        tp = sum(x == c and y == c for x, y in zip(g, p))
        out += [tp, sum(y == c and x != c for x, y in zip(g, p)), sum(x == c and y != c for x, y in zip(g, p))]
    out.append(float(g == p))
    return np.array(out, dtype=float)


def fc_f1_from_sums(s: np.ndarray) -> np.ndarray:
    """Weighted F1 over -, C, E from summed tp/fp/fn (sklearn 'weighted', zero_division=0)."""
    num = np.zeros(s.shape[:-1])
    support = np.zeros(s.shape[:-1])
    for k in range(3):
        tp, fp, fn = s[..., 3 * k], s[..., 3 * k + 1], s[..., 3 * k + 2]
        f1 = np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros_like(tp), where=(2 * tp + fp + fn) != 0)
        num = num + f1 * (tp + fn)
        support = support + (tp + fn)
    return np.divide(num, support, out=np.zeros_like(num), where=support != 0)


def pair(a: list[dict], b: list[dict]):
    assert len(a) == len(b), f"different lengths: {len(a)} vs {len(b)}"
    bad = [i for i, (x, y) in enumerate(zip(a, b)) if norm(x["input"]) != norm(y["input"])]
    assert not bad, f"inputs differ at {len(bad)} positions, first {bad[:5]}"
    ca = np.array([item_counts(x["output"], x["gold"]) for x in a])
    cb = np.array([item_counts(y["output"], y["gold"]) for y in b])
    gold_diff = sum(norm(x["gold"]) != norm(y["gold"]) for x, y in zip(a, b))
    has_hp = all(x["hp"] is not None for x in a + b)
    hp_a = np.array([x["hp"] for x in a], dtype=float) if has_hp else None
    hp_b = np.array([y["hp"] for y in b], dtype=float) if has_hp else None
    return ca, cb, hp_a, hp_b, gold_diff


def f1_from_sums(s: np.ndarray) -> np.ndarray:
    """s[..., 8] summed counts -> macro token F1 over Cause/Effect (0 where undefined)."""
    f1s = []
    for k in range(2):
        pl, gl, cm = s[..., 4 * k], s[..., 4 * k + 1], s[..., 4 * k + 2]
        p = np.divide(cm, pl, out=np.zeros_like(cm), where=pl != 0)
        r = np.divide(cm, gl, out=np.zeros_like(cm), where=gl != 0)
        f1s.append(np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) != 0))
    return (f1s[0] + f1s[1]) / 2


def ar_test(ca, cb, hp_a, hp_b, shuffles: int, seed: int, fa=None, fb=None) -> dict:
    rng = np.random.default_rng(seed)
    n = len(ca)
    swap = rng.random((shuffles, n)) < 0.5
    keep = (~swap).astype(float)
    swp = swap.astype(float)

    res = {}
    obs = f1_from_sums(ca.sum(0)) - f1_from_sums(cb.sum(0))
    d = f1_from_sums(keep @ ca + swp @ cb) - f1_from_sums(swp @ ca + keep @ cb)
    res["F1"] = (100 * f1_from_sums(ca.sum(0)), 100 * f1_from_sums(cb.sum(0)), obs, d)

    if fa is not None:
        obs = fc_f1_from_sums(fa.sum(0)) - fc_f1_from_sums(fb.sum(0))
        d = fc_f1_from_sums(keep @ fa + swp @ fb) - fc_f1_from_sums(swp @ fa + keep @ fb)
        res["F1o"] = (100 * fc_f1_from_sums(fa.sum(0)), 100 * fc_f1_from_sums(fb.sum(0)), obs, d)

    em_a = (ca[:, 3] + ca[:, 7]) / 2
    em_b = (cb[:, 3] + cb[:, 7]) / 2
    pairs = [("EM", em_a, em_b)]
    if fa is not None:
        pairs.append(("EMo", fa[:, 9], fb[:, 9]))
    if hp_a is not None:
        pairs.append(("HP", hp_a, hp_b))
    for name, xa, xb in pairs:
        diff = xa - xb
        obs = diff.mean()
        d = (keep @ diff - swp @ diff) / n
        res[name] = (100 * xa.mean(), 100 * xb.mean(), obs, d)

    out = {}
    for name, (ma, mb, obs, d) in res.items():
        p = (1 + np.sum(np.abs(d) >= abs(obs) - 1e-12)) / (shuffles + 1)
        out[name] = {"a": float(ma), "b": float(mb), "diff": float(100 * obs), "p": float(p)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--shuffles", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--fincausal", action="store_true",
                    help="also test the official FinCausal scorer's F1 (F1o) and EM (EMo)")
    args = ap.parse_args()
    name_a, spec_a = args.a.split("=", 1)
    name_b, spec_b = args.b.split("=", 1)
    sys_a, sys_b = load_system(spec_a), load_system(spec_b)
    ca, cb, hp_a, hp_b, gold_diff = pair(sys_a, sys_b)
    fa = fb = None
    if args.fincausal:
        fa = np.array([fc_counts(x["input"], x["output"], x["gold"]) for x in sys_a])
        fb = np.array([fc_counts(y["input"], y["output"], y["gold"]) for y in sys_b])
    res = ar_test(ca, cb, hp_a, hp_b, args.shuffles, args.seed, fa, fb)
    if args.json:
        print(json.dumps({"a": name_a, "b": name_b, "n": len(ca),
                          "b_gold_differs": int(gold_diff), "results": res}))
        return
    print(f"{name_a} vs {name_b}: n={len(ca)}; each scored on its own gold "
          f"({gold_diff} items where the golds' normalised text differs)")
    for m, r in res.items():
        print(f"  {m:3s} {r['a']:6.2f} vs {r['b']:6.2f}  diff {r['diff']:+6.2f}  p={r['p']:.4f}")


if __name__ == "__main__":
    main()
