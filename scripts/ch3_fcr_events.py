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

Usage (workspace root): ch3_fcr_events.py
"""

from pathlib import Path

SRC = Path("data/sequence_labelling/fcr")
DST = Path("data/sequence_labelling/fcr_events")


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
