"""Span-level GEC evaluation with ERRANT (precision, recall, F0.5).

For every sentence, ERRANT extracts the edits source -> reference and source -> hypothesis.
An edit counts as a true positive when its span and correction string match exactly
(the same criterion as ``errant_compare`` in its default span-based correction mode).
F0.5 weights precision twice as much as recall, the convention used in the CoNLL-2014
and BEA-2019 shared tasks.

Input: JSONL with ``src`` and ``tgt`` fields (e.g. CoEdIT GEC pairs, or W&I+LOCNESS dev
converted with ``scripts/prepare_wi_locness.py --keep-tokenized``).

Requires:  pip install errant && python -m spacy download en_core_web_sm

Usage:
    python evaluate_errant.py --model-dir model_saved/t5-base-gec/best \
        --data data/wi_locness/dev.jsonl --max-samples 1000
"""

from __future__ import annotations

import argparse
import json

import errant

from correct import GrammarCorrector


def edit_set(annotator, src_doc, text: str) -> set[tuple[int, int, str]]:
    edits = annotator.annotate(src_doc, annotator.parse(text))
    return {(e.o_start, e.o_end, e.c_str) for e in edits}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--data", required=True, help="JSONL with src/tgt fields.")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--num-beams", type=int, default=4)
    parser.add_argument("--predictions-out", default=None, help="Optional JSONL with src/tgt/hyp.")
    args = parser.parse_args()

    with open(args.data, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if args.max_samples:
        rows = rows[: args.max_samples]

    corrector = GrammarCorrector(args.model_dir)
    hyps = corrector.correct([r["src"] for r in rows], num_beams=args.num_beams)

    annotator = errant.load("en")
    tp = fp = fn = 0
    for row, hyp in zip(rows, hyps):
        src_doc = annotator.parse(row["src"])
        ref_edits = edit_set(annotator, src_doc, row["tgt"])
        hyp_edits = edit_set(annotator, src_doc, hyp)
        tp += len(ref_edits & hyp_edits)
        fp += len(hyp_edits - ref_edits)
        fn += len(ref_edits - hyp_edits)

    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    beta2 = 0.5 ** 2
    f05 = (1 + beta2) * precision * recall / (beta2 * precision + recall) if precision + recall else 0.0
    exact = sum(h == r["tgt"] for h, r in zip(hyps, rows)) / len(rows)

    print(f"samples={len(rows)}  TP={tp}  FP={fp}  FN={fn}")
    print(f"Precision={precision:.4f}  Recall={recall:.4f}  F0.5={f05:.4f}  ExactMatch={exact:.4f}")

    if args.predictions_out:
        with open(args.predictions_out, "w", encoding="utf-8") as f:
            for row, hyp in zip(rows, hyps):
                f.write(json.dumps({**row, "hyp": hyp}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
