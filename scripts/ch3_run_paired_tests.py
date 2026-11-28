#!/usr/bin/env python3
"""Run every planned chapter 3 paired test and write a Markdown + JSON report.

Pairs (user, 2026-11-27): RL vs standalone SFT per dataset; weak-reward RL vs SFT and
vs Full-reward RL (FCR); ours (RL and SFT) vs each baseline. Approximate
randomisation via scripts/ch3_paired_tests.py (10,000 shuffles, two-sided, seed 0).
Holm correction over all (pair, metric) tests in the report. Pairs whose input files
don't exist yet are listed as pending.

--family headroom runs the SCITE headroom analysis instead (SFT and RL trained on 25% of
the SCITE training set, scripts/ch3_scite_subset.py), as its own Holm family so the main
report's corrections are unchanged.

Usage (workspace root): ch3_run_paired_tests.py OUT_MD [--shuffles N] [--family F]
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
O = "self_critique/output/ch3"
C = "evaluation/output/classifier"
S = "sequence_labelling/models/ch3"


def sft(ds):
    return f"{O}/sft/{ds}/evaluation_output.json:{C}/score-sft-{ds}/inference_results.json"


def rl(ds):
    return f"{O}/rl/{ds}/eval_result.json"  # reward_label = Full evaluator


def weak(r):
    # 0.3 crashed and 0.5 died in its final eval, so their reported outputs are the best
    # step's (800) dev outputs; 0.8 finished normally (final eval of the best model).
    f = "eval_result.json" if r == "0.8" else "mini_eval_result_0.800.json"
    return f"{O}/rl/fcr_weak_{r}/{f}:{C}/score-fcr_weak_{r}/inference_results.json"


def seqtag(ds, name="bert-base"):
    return f"{S}/{name}/{ds}/dev_tagged.json:{C}/score-{name}-{ds}/inference_results.json"


def scite_base(seed):
    return (f"baselines/scite/out_ours/scite_baseline_seed{seed}.json"
            f":{C}/score-scite-baseline-seed{seed}/inference_results.json")


def ntunlpl():
    return (f"baselines/fincausal/runs/final/dev_tagged.json"
            f":{C}/score-ntunlpl-fincausal/inference_results.json")


PAIRS = []
for ds in ("fcr", "fincausal", "scite"):
    PAIRS += [
        (ds, "RL", rl(ds), "SFT", sft(ds)),
        (ds, "RL", rl(ds), "Seq-tag", seqtag(ds)),
        (ds, "SFT", sft(ds), "Seq-tag", seqtag(ds)),
    ]
PAIRS += [
    ("fcr", "RL", rl("fcr"), "SpanBERT", seqtag("fcr", "spanbert-large")),
    ("fcr", "SFT", sft("fcr"), "SpanBERT", seqtag("fcr", "spanbert-large")),
]
for r in ("0.3", "0.5", "0.8"):
    PAIRS += [
        ("fcr", f"{int(float(r) * 100)}% weak RL", weak(r), "SFT", sft("fcr")),
        ("fcr", f"{int(float(r) * 100)}% weak RL", weak(r), "Full RL", rl("fcr")),
    ]
for seed in ("6", "66", "666", "6666", "66666"):
    PAIRS += [
        ("scite", "RL", rl("scite"), f"SCITE-Baseline s{seed}", scite_base(seed)),
        ("scite", "SFT", sft("scite"), f"SCITE-Baseline s{seed}", scite_base(seed)),
    ]
PAIRS += [
    ("fincausal", "RL", rl("fincausal"), "NTUNLPL", ntunlpl()),
    ("fincausal", "SFT", sft("fincausal"), "NTUNLPL", ntunlpl()),
]

SFT_Q25 = f"{O}/sft/scite-q25/evaluation_output.json:{C}/score-sft-scite-q25/inference_results.json"
# scite-q25-sel, not scite-q25: the first run had 16 batches/epoch < eval_batches 20,
# so best-model selection never ran and its final eval is the SFT model.
RL_Q25 = f"{O}/rl/scite-q25-sel/eval_result.json"
HEADROOM = [("scite", "25% RL", RL_Q25, "25% SFT", SFT_Q25)]
for name, spec in (("25% SFT", SFT_Q25), ("25% RL", RL_Q25)):
    HEADROOM += [
        ("scite", name, spec, "SFT", sft("scite")),
        ("scite", name, spec, "RL", rl("scite")),
        ("scite", name, spec, "Seq-tag", seqtag("scite")),
    ]
    HEADROOM += [
        ("scite", name, spec, f"SCITE-Baseline s{seed}", scite_base(seed))
        for seed in ("6", "66", "666", "6666", "66666")
    ]
FAMILIES = {"main": PAIRS, "headroom": HEADROOM}


def exists(spec: str) -> bool:
    return all((ROOT / p).exists() for p in spec.split(":"))


def holm(ps: list[float]) -> list[float]:
    order = sorted(range(len(ps)), key=ps.__getitem__)
    adj = [0.0] * len(ps)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--shuffles", type=int, default=10_000)
    ap.add_argument("--family", choices=FAMILIES, default="main")
    args = ap.parse_args()
    done, pending = [], []
    for ds, na, sa, nb, sb in FAMILIES[args.family]:
        if not (exists(sa) and exists(sb)):
            pending.append((ds, na, nb))
            continue
        out = subprocess.run(
            [sys.executable, "-I", str(ROOT / "scripts/ch3_paired_tests.py"), "--json",
             "--shuffles", str(args.shuffles), f"{na}={sa}", f"{nb}={sb}"]
            + (["--fincausal"] if ds == "fincausal" else []),
            capture_output=True, text=True, check=True, cwd=ROOT,
        ).stdout
        r = json.loads(out)
        r["dataset"] = ds
        done.append(r)
        print(f"{ds}: {na} vs {nb} done", file=sys.stderr)

    flat = [(i, m) for i, r in enumerate(done) for m in r["results"]]
    adj = holm([done[i]["results"][m]["p"] for i, m in flat])
    for (i, m), a in zip(flat, adj):
        done[i]["results"][m]["p_holm"] = a

    md = [
        "# Paired significance tests (chapter 3)"
        + ("" if args.family == "main" else f": {args.family} analysis"),
        "",
        f"Approximate randomisation, {args.shuffles:,} shuffles, two-sided, seed 0; Holm",
        f"correction over all {len(flat)} (pair, metric) tests below. Dev sets; each system",
        "scored on its own gold (identical annotations up to tokenisation). F1 is the",
        "corpus-level thesis token F1; EM per item; HP = Full-evaluator VALID share.",
        "FinCausal pairs also get F1o/EMo: the official FinCausal scorer (as in the thesis",
        "FinCausal rows; `self_critique/scripts/fincausal_eval.py`).",
        "SFT = standalone SFT run (as in the thesis tables). Generated by",
        "`scripts/ch3_run_paired_tests.py`.",
        "",
        "| Dataset | A | B | n | Metric | A | B | A−B | p | p (Holm) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in done:
        for m, v in r["results"].items():
            md.append(
                f"| {r['dataset']} | {r['a']} | {r['b']} | {r['n']} | {m} | {v['a']:.2f} "
                f"| {v['b']:.2f} | {v['diff']:+.2f} | {v['p']:.4f} | {v['p_holm']:.4f} |"
            )
    if pending:
        md += ["", "Pending (inputs not available yet): " + "; ".join(
            f"{d} {a} vs {b}" for d, a, b in pending) + "."]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(md) + "\n")
    args.out.with_suffix(".json").write_text(json.dumps(done, indent=1))
    print(f"wrote {args.out} ({len(done)} pairs, {len(pending)} pending)")


if __name__ == "__main__":
    main()
