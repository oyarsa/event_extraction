#!/usr/bin/env python3
"""Build the data splits for the NTUNLPL (FinCausal 2020 Task 2 winner) baseline.

- cv0..cv4: 5-fold cross-validation over Trial + Practice (1,750 items), as in the
  paper's self-evaluation (Kao et al. 2020, Table 1). Items that share a text section
  (indices like 0001.00005.1 / .2) stay in the same fold, so no text appears in both
  train and test. Practice indices get a "1" prefix in these splits because Trial and
  Practice reuse index values for different texts (see main). Folds are seeded; the
  paper's exact folds are unknown.
- final: train on Practice (our train split), test on Trial (our dev split), which is
  how every other model in the chapter is evaluated.

Lines are copied verbatim (no CSV re-serialisation) so NTUNLPL's own reader sees
exactly the official files. Each split gets data/{train,test,test_gold}.csv; test.csv
keeps only "Index; Text", like the official blind file.

Usage: make_splits.py RAW_2020_DIR OUT_DIR
"""

import random
import sys
from pathlib import Path

import pandas as pd

N_FOLDS = 5
SEED = 0


def read_lines(path: Path) -> tuple[str, list[str]]:
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    header, rows = lines[0], [line for line in lines[1:] if line.strip()]
    n = len(pd.read_csv(path, delimiter=";"))
    assert n == len(rows), f"{path}: {n} CSV rows vs {len(rows)} lines (multi-line field?)"
    return header, rows


def group_of(row: str) -> str:
    index = row.split(";", 1)[0].strip()
    return ".".join(index.split(".")[:2])


def write_split(out: Path, header: str, train: list[str], test: list[str]) -> None:
    data = out / "data"
    data.mkdir(parents=True, exist_ok=True)
    (data / "train.csv").write_text("\n".join([header, *train]) + "\n", encoding="utf-8")
    (data / "test_gold.csv").write_text("\n".join([header, *test]) + "\n", encoding="utf-8")
    blind = ["Index; Text"] + ["; ".join(r.split("; ")[:2]) for r in test]
    (data / "test.csv").write_text("\n".join(blind) + "\n", encoding="utf-8")
    print(f"{out.name}: train {len(train)}, test {len(test)}")


def main(raw: Path, out: Path) -> None:
    header, trial = read_lines(raw / "dev.csv")  # Trial (641) = our dev split
    header2, practice = read_lines(raw / "train.csv")  # Practice (1,109) = our train
    assert header == header2, (header, header2)

    # Trial and Practice reuse 46 index values for different texts. The official
    # scorer pools items sharing a root index (0001.00005.1, .2, ...) as relations of one
    # text, so mixing the two sets in a fold pairs labels across different texts (it
    # crashed on a length mismatch in one fold, and could silently mis-score others).
    # Prefix Practice indices with "1" (0001.00005.1 -> 10001.00005.1) to keep them
    # distinct; the format (dot count) is unchanged.
    practice_cv = ["1" + r.lstrip() for r in practice]
    rows = trial + practice_cv
    groups = sorted({group_of(r) for r in rows})
    random.Random(SEED).shuffle(groups)
    fold_of = {g: i % N_FOLDS for i, g in enumerate(groups)}
    for k in range(N_FOLDS):
        test = [r for r in rows if fold_of[group_of(r)] == k]
        train = [r for r in rows if fold_of[group_of(r)] != k]
        write_split(out / f"cv{k}", header, train, test)

    write_split(out / "final", header, practice, trial)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
