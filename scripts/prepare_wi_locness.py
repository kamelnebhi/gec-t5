"""Convert BEA-2019 W&I+LOCNESS M2 files into src/tgt JSONL for ``train_t5_gec.py``.

W&I+LOCNESS (Write & Improve + LOCNESS) is the standard learner-English GEC benchmark
from the BEA-2019 shared task. It is distributed under a non-commercial licence; request
and download it from https://www.cl.cam.ac.uk/research/nl/bea2019st/ and unpack it into
``data/wi+locness/``.

M2 format (one block per sentence):
    S This are a sentence .
    A 1 2|||R:VERB:SVA|||is|||REQUIRED|||-NONE-|||0

Edits from a single annotator are applied right-to-left to obtain the corrected sentence.
Sentences are tokenised in M2; a light detokeniser restores normal spacing so the data
matches the untokenised CoEdIT style.

Usage:
    python scripts/prepare_wi_locness.py \
        --m2 data/wi+locness/m2/ABC.train.gold.bea19.m2 --output data/wi_locness/train.jsonl
    python scripts/prepare_wi_locness.py \
        --m2 data/wi+locness/m2/ABCN.dev.gold.bea19.m2 --output data/wi_locness/dev.jsonl --keep-tokenized
"""

from __future__ import annotations

import argparse
import json
import os
import re


def detokenize(text: str) -> str:
    text = re.sub(r"\s+([.,!?;:%)\]}])", r"\1", text)
    text = re.sub(r"([(\[{$])\s+", r"\1", text)
    text = re.sub(r"\s+(n't|'s|'re|'ve|'m|'ll|'d)\b", r"\1", text)
    text = re.sub(r'"\s+(.*?)\s+"', r'"\1"', text)
    return text.strip()


def apply_edits(tokens: list[str], edits: list[tuple[int, int, str]]) -> list[str]:
    corrected = list(tokens)
    # Apply from the end so earlier offsets stay valid.
    for start, end, correction in sorted(edits, key=lambda e: (e[0], e[1]), reverse=True):
        replacement = correction.split() if correction else []
        corrected[start:end] = replacement
    return corrected


def read_m2(path: str, annotator: int):
    with open(path, encoding="utf-8") as f:
        blocks = f.read().strip().split("\n\n")
    for block in blocks:
        lines = block.strip().split("\n")
        if not lines or not lines[0].startswith("S "):
            continue
        tokens = lines[0][2:].split()
        edits = []
        for line in lines[1:]:
            if not line.startswith("A "):
                continue
            span, etype, correction, *_rest, ann = line[2:].split("|||")
            if etype in ("noop", "UNK") or int(ann) != annotator:
                continue
            start, end = map(int, span.split())
            if start < 0:
                continue
            edits.append((start, end, correction.strip()))
        yield tokens, apply_edits(tokens, edits)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--m2", required=True, nargs="+", help="One or more .m2 files.")
    parser.add_argument("--output", required=True, help="Output JSONL path.")
    parser.add_argument("--annotator", type=int, default=0)
    parser.add_argument("--keep-tokenized", action="store_true",
                        help="Keep M2 tokenisation (use for ERRANT evaluation against the gold M2).")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    n_total = n_changed = 0
    with open(args.output, "w", encoding="utf-8") as out:
        for path in args.m2:
            for src_tokens, tgt_tokens in read_m2(path, args.annotator):
                src, tgt = " ".join(src_tokens), " ".join(tgt_tokens)
                if not args.keep_tokenized:
                    src, tgt = detokenize(src), detokenize(tgt)
                out.write(json.dumps({"src": src, "tgt": tgt}, ensure_ascii=False) + "\n")
                n_total += 1
                n_changed += src != tgt
    print(f"Wrote {n_total} pairs ({n_changed} with corrections) to {args.output}")


if __name__ == "__main__":
    main()
