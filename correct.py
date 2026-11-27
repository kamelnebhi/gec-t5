"""Correct text with a fine-tuned T5 GEC model.

Usage:
    python correct.py --model-dir model_saved/t5-base-gec/best --text "She go to school every days."
    python correct.py --model-dir model_saved/t5-base-gec/best --input-file sentences.txt
"""

from __future__ import annotations

import argparse

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


class GrammarCorrector:
    def __init__(self, model_dir: str, prefix: str = "grammar: ", device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_dir).to(self.device).eval()
        self.prefix = prefix

    @torch.no_grad()
    def correct(self, texts: list[str], max_length: int = 256, num_beams: int = 4, batch_size: int = 16) -> list[str]:
        outputs = []
        for i in range(0, len(texts), batch_size):
            batch = [self.prefix + t for t in texts[i:i + batch_size]]
            enc = self.tokenizer(batch, return_tensors="pt", padding=True, truncation=True,
                                 max_length=max_length).to(self.device)
            generated = self.model.generate(**enc, max_length=max_length, num_beams=num_beams)
            outputs.extend(self.tokenizer.batch_decode(generated, skip_special_tokens=True))
        return [o.strip() for o in outputs]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--text")
    group.add_argument("--input-file", help="One sentence per line.")
    parser.add_argument("--num-beams", type=int, default=4)
    args = parser.parse_args()

    texts = [args.text] if args.text else [l.rstrip("\n") for l in open(args.input_file, encoding="utf-8") if l.strip()]
    corrector = GrammarCorrector(args.model_dir)
    for src, hyp in zip(texts, corrector.correct(texts, num_beams=args.num_beams)):
        print(f"IN : {src}\nOUT: {hyp}\n")


if __name__ == "__main__":
    main()
