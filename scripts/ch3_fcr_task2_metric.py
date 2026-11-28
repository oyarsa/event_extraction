#!/usr/bin/env python3
"""Score FCR event-extraction predictions with Yang et al. (2022)'s metric, as described.

Their Table 4 "Event Causality Extraction" columns are F1 = "Macro F1", defined (eq. 1)
as the mean of label-wise F1 scores, and EM = exact match. For the tagging task in §4.2
the labels are B, I, O, so F1 is token-level macro-F1 over {B, I, O} and EM is the share
of instances whose whole tag sequence is right. Their scorer isn't released; this is
the reading the paper supports. Also prints strict span-level P/R/F1 (a span counts if
both boundaries match) as a sensitivity check.

"event QA" is the candidate reading of Yang et al.'s numbers: each gold event span is
an answer, scored with their QA metric (qa/span/qa_span.py compute_f1: bag-of-tokens
F1; EM = exact span) against the best-matching predicted span, averaged over gold
events. On per-text role-free data (scripts/ch3_fcr_events.py) BERT-base lands within
~1-3 F1 / ~1-5 EM of their Table 4 row. Tokens are compared as tokenised in the data
(no SQuAD normalisation).

Input: CoNLL files from sequence_labelling/predict.py ("token gold pred" per line,
blank line between instances). A line with only two fields (predict.py copies lines
starting with "#" unchanged) is scored as pred O.

Usage: ch3_fcr_task2_metric.py PRED.conllu [PRED.conllu ...]
"""

import sys
from collections import Counter


def read(path: str) -> list[tuple[list[str], list[str], list[str]]]:
    items = []
    for block in open(path, encoding="utf-8").read().strip().split("\n\n"):
        rows = [line.split(" ") for line in block.split("\n")]
        rows = [r if len(r) >= 3 else [*r, "O"] for r in rows]
        items.append(([r[0] for r in rows], [r[-2] for r in rows], [r[-1] for r in rows]))
    return items


def roleless(tag: str) -> str:
    return tag.split("-")[0]


def spans(tags: list[str]) -> set[tuple[int, int]]:
    out, start = set(), None
    for i, t in enumerate([*tags, "O"]):
        if start is not None and t != "I":
            out.add((start, i))
            start = None
        if t == "B" or (t == "I" and start is None):
            start = i
    return out


def bag_f1(gold: list[str], pred: list[str]) -> float:
    if not gold or not pred:
        return float(gold == pred)
    n = sum((Counter(gold) & Counter(pred)).values())
    if n == 0:
        return 0.0
    p, r = n / len(pred), n / len(gold)
    return 2 * p * r / (p + r)


def event_qa(items: list[tuple[list[str], list[str], list[str]]]) -> tuple[float, float]:
    """Per gold event: best bag-of-tokens F1 over predicted spans, and exact span match."""
    f1s, ems = [], []
    for tokens, gold, pred in items:
        gold, pred = [roleless(t) for t in gold], [roleless(t) for t in pred]
        ps = spans(pred)
        for s, e in spans(gold):
            g = tokens[s:e]
            f1s.append(max([bag_f1(g, tokens[a:b]) for a, b in ps] or [0.0]))
            ems.append(float((s, e) in ps))
    return 100 * sum(f1s) / len(f1s), 100 * sum(ems) / len(ems)


def score(items: list[tuple[list[str], list[str], list[str]]]) -> dict[str, float]:
    tp, fp, fn = Counter(), Counter(), Counter()
    exact = 0
    stp = sfp = sfn = 0
    for _, gold, pred in items:
        gold, pred = [roleless(t) for t in gold], [roleless(t) for t in pred]
        exact += gold == pred
        for g, p in zip(gold, pred):
            if g == p:
                tp[g] += 1
            else:
                fp[p] += 1
                fn[g] += 1
        gs, ps = spans(gold), spans(pred)
        stp += len(gs & ps)
        sfp += len(ps - gs)
        sfn += len(gs - ps)
    f1s = {}
    for label in ("B", "I", "O"):
        p = tp[label] / (tp[label] + fp[label]) if tp[label] + fp[label] else 0.0
        r = tp[label] / (tp[label] + fn[label]) if tp[label] + fn[label] else 0.0
        f1s[label] = 2 * p * r / (p + r) if p + r else 0.0
    qa_f1, qa_em = event_qa(items)
    sp = stp / (stp + sfp) if stp + sfp else 0.0
    sr = stp / (stp + sfn) if stp + sfn else 0.0
    return {
        "n": len(items),
        "macro_f1": 100 * sum(f1s.values()) / 3,
        **{f"f1_{k}": 100 * v for k, v in f1s.items()},
        "em": 100 * exact / len(items),
        "span_p": 100 * sp,
        "span_r": 100 * sr,
        "span_f1": 100 * (2 * sp * sr / (sp + sr) if sp + sr else 0.0),
        "qa_f1": qa_f1,
        "qa_em": qa_em,
    }


def main() -> None:
    for path in sys.argv[1:]:
        s = score(read(path))
        print(
            f"{path}: n={s['n']} macro-F1 {s['macro_f1']:.2f} (B {s['f1_B']:.2f} / "
            f"I {s['f1_I']:.2f} / O {s['f1_O']:.2f}) EM {s['em']:.2f} | span "
            f"P {s['span_p']:.2f} R {s['span_r']:.2f} F1 {s['span_f1']:.2f} | event QA "
            f"F1 {s['qa_f1']:.2f} EM {s['qa_em']:.2f}"
        )


if __name__ == "__main__":
    main()
