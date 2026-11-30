# gec-t5

**Grammatical error correction (GEC)** with a fine-tuned T5 model, treated as a sequence-to-sequence problem: `"grammar: She go to school every days."` → `"She goes to school every day."`

## Problem

Learner writing contains spelling, agreement, tense, article and word-order errors. A GEC model rewrites a sentence into its corrected form. That output is useful by itself as feedback, and it can also feed downstream scoring (see the companion repo *multitask-essay-scoring*, which uses corrections as a second input).

## Approach

- **Model**: `google-t5/t5-base` (220M parameters), fine-tuned with `Seq2SeqTrainer`, dynamic padding, and `-100` label masking for pad tokens.
- **Data**: the GEC subset of Grammarly's [CoEdIT](https://huggingface.co/datasets/grammarly/coedit). CoEdIT's instruction prefixes ("Fix grammar: …") are stripped and replaced with a single fixed T5 prefix. **W&I+LOCNESS** (BEA-2019) can optionally be mixed in.
- **Validation metrics** (cheap, computed during training): exact match and sacreBLEU on generated outputs. The best checkpoint is selected by exact match.
- **GEC metric**: `evaluate_errant.py` computes the standard ERRANT span-based **P / R / F0.5**.

```
.
├── train_t5_gec.py              # fine-tuning
├── correct.py                   # inference (CLI + GrammarCorrector class)
├── evaluate_errant.py           # ERRANT P/R/F0.5
├── configs/t5_base_gec.yaml
└── scripts/prepare_wi_locness.py  # BEA-2019 M2 -> src/tgt JSONL
```

## Data

| Dataset | Licence | Use |
|---|---|---|
| [grammarly/coedit](https://huggingface.co/datasets/grammarly/coedit), `task == "gec"` | Apache-2.0 | default train / validation / test (downloaded automatically) |
| [W&I+LOCNESS v2.1](https://www.cl.cam.ac.uk/research/nl/bea2019st/) (BEA-2019) | non-commercial; request access | optional extra training data and the standard dev set |

Prepare W&I+LOCNESS after downloading it into `data/wi+locness/`:

```bash
python scripts/prepare_wi_locness.py --m2 data/wi+locness/m2/ABC.train.gold.bea19.m2 \
  --output data/wi_locness/train.jsonl
python scripts/prepare_wi_locness.py --m2 data/wi+locness/m2/ABCN.dev.gold.bea19.m2 \
  --output data/wi_locness/dev.jsonl
```

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm   # only for ERRANT

# Train on CoEdIT (+ optional W&I+LOCNESS)
python train_t5_gec.py --config configs/t5_base_gec.yaml
python train_t5_gec.py --config configs/t5_base_gec.yaml --extra-train-files data/wi_locness/train.jsonl

# Correct text
python correct.py --model-dir model_saved/t5-base-gec/best --text "I has went to the store yesterday."

# ERRANT evaluation
python evaluate_errant.py --model-dir model_saved/t5-base-gec/best --data data/wi_locness/dev.jsonl
```

Training on a single 24 GB GPU uses bf16 when it's supported. T5 is numerically unstable in fp16, so fp16 is deliberately not used.

## Expected results

> **Status:** experiments in progress. The table below will be filled with measured numbers (no estimates).

| Train data | Eval set | Exact match | BLEU | ERRANT P | ERRANT R | ERRANT F0.5 |
|---|---|---|---|---|---|---|
| CoEdIT GEC | CoEdIT validation (GEC) | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| CoEdIT GEC + W&I train | W&I+LOCNESS dev | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |

For context, the best system in the BEA-2019 shared task (restricted track) reached about 69 F0.5 on the W&I+LOCNESS test set (Bryant et al., 2019), using much larger models and more data. Expect a t5-base model to score lower.

## Credits

- T5: Raffel, C., et al. (2020). *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer.*
- CoEdIT: Raheja, V., et al. (2023). *CoEdIT: Text Editing by Task-Specific Instruction Tuning.*
- W&I+LOCNESS / BEA-2019: Bryant, C., et al. (2019). *The BEA-2019 Shared Task on Grammatical Error Correction.*
- ERRANT: Bryant, C., Felice, M., & Briscoe, T. (2017). [github.com/chrisjbryant/errant](https://github.com/chrisjbryant/errant).

## License

MIT (see `LICENSE`). Datasets keep their own licences.
