#!/usr/bin/env python3
"""
HW3 - For fine-tuning
Comparing the models with different parameters
"""

import inspect

import numpy as np
from datasets import load_dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

CANDIDATE_MODELS = [
    {"model_name": "distilbert/distilbert-base-uncased", "learning_rate": 5e-5, "batch_size": 16},
    {"model_name": "distilbert/distilbert-base-uncased", "learning_rate": 3e-5, "batch_size": 16},
    {"model_name": "microsoft/codebert-base", "learning_rate": 5e-5, "batch_size": 16},
]
OUTPUT_DIR = "web_attack_finetuned_model"
DATASET_ID = "YangYang-Research/web-attack-detection"
SPLIT_SEED = 42
MAX_TRAIN_ROWS = 12000
MAX_VAL_ROWS = 3000
NUM_EPOCHS = 3
LABEL2ID = {"legit": 0, "payload": 1}
ID2LABEL = {0: "legit", 1: "payload"}


def map_raw_label(raw_val):
    text = str(raw_val).strip().lower()
    if text in {"0", "legit", "normal", "legitimate", "ham"}:
        return 0
    if text in {"1", "payload", "attack", "malicious", "anomalous", "spam"}:
        return 1
    return int(raw_val)


def normalise_columns(ds):
    """Expected columns: text (Sentence) and label (0/1). Standardises Hub column names."""
    if "Sentence" in ds.column_names and "text" not in ds.column_names:
        ds = ds.rename_column("Sentence", "text")
    elif "sentence" in ds.column_names and "text" not in ds.column_names:
        ds = ds.rename_column("sentence", "text")

    if "Label" in ds.column_names and "label" not in ds.column_names:
        ds = ds.rename_column("Label", "label")
    elif "labels" in ds.column_names and "label" not in ds.column_names:
        ds = ds.rename_column("labels", "label")

    if "text" not in ds.column_names:
        raise ValueError(f"Expected a 'text' or 'Sentence' column; got {ds.column_names}")
    if "label" not in ds.column_names:
        raise ValueError(f"Expected a 'label' or 'Label' column; got {ds.column_names}")

    ds = ds.filter(lambda row: row["text"] is not None and str(row["text"]).strip() != "")
    ds = ds.map(lambda row: {"text": str(row["text"]), "label": map_raw_label(row["label"])})
    return ds


def take_slice(ds, n, seed=SPLIT_SEED):
    """Shuffle a dataset with a fixed seed and select up to `n` rows."""
    ds = ds.shuffle(seed=seed)
    if n is not None and n < len(ds):
        return ds.select(range(n))
    return ds


class PrintEpochValCallback(TrainerCallback):
    """Print a short validation line after each epoch, so you can watch for overfitting."""

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if not metrics or "eval_loss" not in metrics:
            return
        acc = metrics.get("eval_accuracy")
        acc_s = f"{acc:.4f}" if isinstance(acc, (int, float)) else "n/a"
        epoch_s = f"{state.epoch:.0f}" if state.epoch is not None else "?"
        print(f"Epoch {epoch_s}  validation loss={metrics['eval_loss']:.4f}  accuracy={acc_s}")


def compute_metrics(eval_pred):
    """Compute classification accuracy from model logits and ground-truth labels."""
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    accuracy = float((preds == labels).mean())
    return {"accuracy": accuracy}


def training_arguments(output_dir, learning_rate=5e-5, batch_size=16):
    """Build TrainingArguments; transformers 4.46+ uses eval_strategy, earlier uses evaluation_strategy."""
    kwargs = dict(
        output_dir=output_dir,
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=learning_rate,
        logging_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=1,
        report_to="none",
        seed=SPLIT_SEED,
#       use_cpu=True,
        bf16=True,
        dataloader_pin_memory=False,
        dataloader_num_workers=0
    )
    params = inspect.signature(TrainingArguments.__init__).parameters
    if "eval_strategy" in params:
        kwargs["eval_strategy"] = "epoch"
    else:
        kwargs["evaluation_strategy"] = "epoch"
    return TrainingArguments(**kwargs)


def finetune(
    model_name,
    output_dir=OUTPUT_DIR,
    max_train_rows=MAX_TRAIN_ROWS,
    max_val_rows=MAX_VAL_ROWS,
    learning_rate=5e-5,
    batch_size=16,
    save_output=True,
):
    """
    Fine-tune a candidate model on YangYang-Research/web-attack-detection with Trainer (CPU).

    Steps: load Hub dataset -> hold out a validation split -> tokenise ->
    Trainer (eval after each epoch) -> train -> optionally save best checkpoint.
    Returns a dictionary containing validation metrics and run objects.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    bundle = load_dataset(DATASET_ID)
    if hasattr(bundle, "column_names") and not hasattr(bundle, "keys"):
        data = normalise_columns(bundle).shuffle(seed=SPLIT_SEED)
        train_raw = data.select(range(min(max_train_rows, len(data))))
        rest_start = len(train_raw)
        rest_end = min(rest_start + max_val_rows, len(data))
        if rest_start >= len(data):
            raise ValueError("Not enough rows to make a validation split.")
        val_raw = data.select(range(rest_start, rest_end))
        val_source = "held-out remainder of the only available split"
    else:
        train_raw = take_slice(normalise_columns(bundle["train"]), max_train_rows, seed=SPLIT_SEED)
        if "validation" in bundle:
            val_raw = take_slice(normalise_columns(bundle["validation"]), max_val_rows, seed=SPLIT_SEED)
            val_source = "official validation split"
        elif "test" in bundle:
            val_raw = take_slice(normalise_columns(bundle["test"]), max_val_rows, seed=SPLIT_SEED)
            val_source = "official test split (held out from training)"
        else:
            leftover = normalise_columns(bundle["train"]).shuffle(seed=SPLIT_SEED)
            start = len(train_raw)
            end = min(start + max_val_rows, len(leftover))
            if start >= len(leftover):
                raise ValueError("Not enough train rows to make a held-out validation split.")
            val_raw = leftover.select(range(start, end))
            val_source = "held-out remainder of the train split"

    print(f"Base model: {model_name}")
    print(f"Training rows: {len(train_raw)}  Validation rows: {len(val_raw)} ({val_source})")
    print(f"Epochs: {NUM_EPOCHS} | LR: {learning_rate} | Batch size: {batch_size} | Seed: {SPLIT_SEED}")
    print("After each epoch, validation loss and accuracy are printed.")

    def tokenize(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            padding="max_length",
            #max_length=128,
            max_length=256,
        )

    def prepare(ds):
        drop_cols = [c for c in ds.column_names if c != "label"]
        return ds.map(tokenize, batched=True, remove_columns=drop_cols)

    train_ds = prepare(train_raw)
    val_ds = prepare(val_raw)

    run_ckpt_dir = f"ckpt_{model_name.replace('/', '_')}"
    args = training_arguments(run_ckpt_dir, learning_rate=learning_rate, batch_size=batch_size)

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
        callbacks=[PrintEpochValCallback()],
    )

    print("Starting trainer.train() ...")
    trainer.train()

    print("Per-epoch validation summary:")
    print("epoch  eval_loss  eval_accuracy")
    for row in trainer.state.log_history:
        if "eval_loss" in row:
            ep = row.get("epoch", 0)
            acc = row.get("eval_accuracy")
            acc_s = f"{acc:.4f}" if isinstance(acc, (int, float)) else "n/a"
            print(f"{ep:.0f}      {row['eval_loss']:.4f}     {acc_s}")

    best_eval = trainer.evaluate()
    best_acc = round(float(best_eval.get("eval_accuracy", 0.0)), 4)

    if save_output:
        trainer.save_model(output_dir)
        tokenizer.save_pretrained(output_dir)
        model.config.save_pretrained(output_dir)

    return {
        "model_name": model_name,
        "best_val_accuracy": best_acc,
        "trainer": trainer,
        "tokenizer": tokenizer,
        "model": model,
    }


def main():
    """Main entry point: compare candidate models and save the winner."""
    print(f"ISOM5160 Homework 3 Fine-Tuning — Student ID: 20104101")
    print(f"Dataset: {DATASET_ID})")
    print(f"HF model folder (same folder as this .py): {OUTPUT_DIR}/")

    results = []
    for cfg in CANDIDATE_MODELS:
        print("=" * 68)
        res = finetune(
            model_name=cfg["model_name"],
            output_dir=OUTPUT_DIR,
            learning_rate=cfg["learning_rate"],
            batch_size=cfg["batch_size"],
            save_output=False,
        )
        results.append(res)

    best = max(results, key=lambda r: r["best_val_accuracy"])
    best["trainer"].save_model(OUTPUT_DIR)
    best["tokenizer"].save_pretrained(OUTPUT_DIR)
    best["model"].config.save_pretrained(OUTPUT_DIR)

    print(f"Best Model: {best['model_name']} (val_accuracy={best['best_val_accuracy']:.2%})")
    print(f"Done. Hugging Face-format files saved under: {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
