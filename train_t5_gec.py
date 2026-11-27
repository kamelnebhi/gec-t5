"""Fine-tune T5 for grammatical error correction (GEC) as text-to-text generation.

Input:  "grammar: <sentence with errors>"
Target: "<corrected sentence>"

Default training data is the GEC subset of Grammarly's CoEdIT dataset (public,
Apache-2.0). Additional parallel data, e.g. W&I+LOCNESS converted with
``scripts/prepare_wi_locness.py``, can be mixed in with ``--extra-train-files``.

Metrics computed during evaluation: exact match and sacreBLEU. For the standard GEC
metric (ERRANT span-level F0.5) run ``evaluate_errant.py`` on the trained model.

Usage:
    python train_t5_gec.py --config configs/t5_base_gec.yaml
    python train_t5_gec.py --config configs/t5_base_gec.yaml --extra-train-files data/wi_locness/train.jsonl
"""

from __future__ import annotations

import argparse
import os

import evaluate
import numpy as np
import sacrebleu
import torch
import yaml
from datasets import DatasetDict, concatenate_datasets, load_dataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--extra-train-files", nargs="*", default=[],
                        help="Local JSONL files with 'src' and 'tgt' fields added to the training split.")
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


def strip_instruction(example: dict) -> dict:
    """CoEdIT sources start with an instruction such as 'Fix grammar: ...'. Remove it."""
    src = example["src"]
    head, sep, rest = src.partition(": ")
    if sep and len(head.split()) <= 8:  # instructions are short; avoid cutting real sentences
        src = rest
    return {"src": src.strip(), "tgt": example["tgt"].strip()}


def load_gec_data(cfg: dict, extra_files: list[str]) -> DatasetDict:
    data_cfg = cfg["data"]
    coedit = load_dataset(data_cfg["dataset_id"])
    coedit = coedit.filter(lambda ex: ex["task"] == "gec").map(strip_instruction)
    coedit = coedit.select_columns(["src", "tgt"])

    split = coedit["train"].train_test_split(test_size=data_cfg["validation_size"], seed=cfg["seed"])
    train, validation = split["train"], split["test"]
    test = coedit["validation"]  # held-out CoEdIT validation split used as test set

    if extra_files:
        extra = load_dataset("json", data_files=extra_files, split="train").select_columns(["src", "tgt"])
        print(f"Adding {len(extra)} extra training pairs from {extra_files}")
        train = concatenate_datasets([train, extra]).shuffle(seed=cfg["seed"])

    # Drop identity pairs if requested (they teach the model to copy).
    if data_cfg.get("drop_unchanged_ratio", 0) > 0:
        unchanged = train.filter(lambda ex: ex["src"] == ex["tgt"])
        changed = train.filter(lambda ex: ex["src"] != ex["tgt"])
        keep = int(len(unchanged) * (1 - data_cfg["drop_unchanged_ratio"]))
        train = concatenate_datasets([changed, unchanged.shuffle(seed=cfg["seed"]).select(range(keep))])

    for name, max_n in (("train", "max_train_samples"), ("validation", "max_eval_samples")):
        if data_cfg.get(max_n):
            ds = train if name == "train" else validation
            ds = ds.shuffle(seed=cfg["seed"]).select(range(min(data_cfg[max_n], len(ds))))
            if name == "train":
                train = ds
            else:
                validation = ds

    dataset = DatasetDict({"train": train, "validation": validation, "test": test})
    print(dataset)
    return dataset


def main() -> None:
    args = parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    output_dir = args.output_dir or cfg["output_dir"]
    prefix = cfg["prefix"]

    dataset = load_gec_data(cfg, args.extra_train_files)
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_id"])
    model = AutoModelForSeq2SeqLM.from_pretrained(cfg["model_id"])

    def preprocess(batch):
        model_inputs = tokenizer([prefix + s for s in batch["src"]], truncation=True,
                                 max_length=cfg["max_source_length"])
        labels = tokenizer(text_target=batch["tgt"], truncation=True, max_length=cfg["max_target_length"])
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    tokenized = dataset.map(preprocess, batched=True, remove_columns=["src", "tgt"])
    collator = DataCollatorForSeq2Seq(tokenizer, model=model, label_pad_token_id=-100)
    exact_match = evaluate.load("exact_match")

    def compute_metrics(eval_pred):
        predictions, labels = eval_pred
        if isinstance(predictions, tuple):
            predictions = predictions[0]
        # Generated ids can contain -100 padding from the trainer; clip to the vocab.
        predictions = np.where(predictions < 0, tokenizer.pad_token_id, predictions)
        decoded_preds = [p.strip() for p in tokenizer.batch_decode(predictions, skip_special_tokens=True)]
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        decoded_labels = [t.strip() for t in tokenizer.batch_decode(labels, skip_special_tokens=True)]
        return {
            "exact_match": exact_match.compute(predictions=decoded_preds, references=decoded_labels)["exact_match"],
            "bleu": sacrebleu.corpus_bleu(decoded_preds, [decoded_labels]).score,
        }

    training_args = Seq2SeqTrainingArguments(
        output_dir=output_dir,
        eval_strategy="steps",
        eval_steps=cfg["eval_steps"],
        save_strategy="steps",
        save_steps=cfg["eval_steps"],
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="exact_match",
        learning_rate=cfg["learning_rate"],
        per_device_train_batch_size=cfg["train_batch_size"],
        per_device_eval_batch_size=cfg["eval_batch_size"],
        weight_decay=cfg["weight_decay"],
        num_train_epochs=cfg["num_epochs"],
        warmup_ratio=cfg.get("warmup_ratio", 0.0),
        predict_with_generate=True,
        generation_max_length=cfg["max_target_length"],
        generation_num_beams=cfg.get("num_beams", 1),
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),  # T5 is unstable in fp16
        logging_steps=50,
        seed=cfg["seed"],
        report_to="wandb" if os.environ.get("WANDB_PROJECT") else "none",
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        tokenizer=tokenizer,
        data_collator=collator,
        compute_metrics=compute_metrics,
    )
    trainer.train()

    final_dir = os.path.join(output_dir, "best")
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)
    print(f"Best model saved to {final_dir}")

    test_metrics = trainer.evaluate(tokenized["test"], metric_key_prefix="test")
    trainer.log_metrics("test", test_metrics)
    trainer.save_metrics("test", test_metrics)


if __name__ == "__main__":
    main()
