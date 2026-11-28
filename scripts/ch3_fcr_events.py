#!/usr/bin/env python3
"""Build the FCR Task 2 event-extraction data as Yang et al. (2022, §4.2) describe it.

Their extraction task is multi-span tagging of a whole text: "We set the label for the
first token of a cause or effect to 'B', the rest of the tokens within the detected
text chunks are given the label 'I', and the other words ... 'O'". So the instance is a
text (not a triple), every cause/effect span of every triple in it is tagged, and the
tags carry no role. (Roles can't be kept anyway: in ~half of the multi-triple texts a
token is a cause in one triple and an effect in another.) Cause/effect roles and the
relation are then their separate fine-grained classification step.

Input: our per-triple BIO files (data/sequence_labelling/fcr/{train,dev,test}.txt, built
from the public FCR release, same splits). Output: one item per unique text, in the same
"token tag" format, at data/sequence_labelling/fcr_events/. A token gets B if any span
starts there, I if it's inside any span, else O.

--roles keeps the roles instead (B-Cause/I-Cause/B-Effect/I-Effect, all relations of a
text merged; output fcr_events_roles/). A token that is a cause in one relation and an
effect in another keeps the first relation's role (file order). This is the other
reading of "multi-span" extraction: the multi-span answers per role, scored with their
QA metric as bags of tokens (scripts/ch3_fcr_qa_metric.py).

Usage (workspace root): ch3_fcr_events.py [--roles]
"""

import sys

from pathlib import Path

SRC = Path("data/sequence_labelling/fcr")
ROLES = "--roles" in sys.argv[1:]
DST = Path("data/sequence_labelling/fcr_events" + ("_roles" if ROLES else ""))


def main() -> None:
    DST.mkdir(parents=True, exist_ok=True)
    for split in ("train", "dev", "test"):
        blocks = (SRC / f"{split}.txt").read_text(encoding="utf-8").strip().split("\n\n")
        texts: dict[tuple[str, ...], list[str]] = {}
        for block in blocks:
            rows = [line.split(" ") for line in block.split("\n")]
            tokens = tuple(r[0] for r in rows)
            tags = texts.setdefault(tokens, ["O"] * len(tokens))
            for i, r in enumerate(rows):
                if ROLES:
                    if r[1] != "O" and (tags[i] == "O" or (r[1].startswith("B-")
                                        and tags[i] == "I-" + r[1][2:])):
                        tags[i] = r[1]
                    continue
                if r[1].startswith("B-"):
                    tags[i] = "B"
                elif r[1].startswith("I-") and tags[i] == "O":
                    tags[i] = "I"
        out = "\n\n".join(
            "\n".join(f"{t} {g}" for t, g in zip(tokens, tags))
            for tokens, tags in texts.items()
        )
        (DST / f"{split}.txt").write_text(out + "\n", encoding="utf-8")
        print(f"{split}: {len(blocks)} triples -> {len(texts)} texts")


if __name__ == "__main__":
    main()
