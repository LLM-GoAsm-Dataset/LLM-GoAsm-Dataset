"""CodeBERT (microsoft/codebert-base) stylometry classifier with sliding-window support."""

import os
import json
import joblib
import torch
from transformers import (
    AutoTokenizer,
    RobertaForSequenceClassification,
    Trainer,
    TrainingArguments,
)
from utils import (
    DataSplit,
    LabelAwarePaddingCollator,
    make_compute_metrics,
    DocumentChunker,
    StylometryDataset,
    MLflowEpochCallback,
    unwrap_compiled,
)

MODEL_ID = "microsoft/codebert-base"
MODEL_TYPE = "codebert"

# All hyperparameters in one place – used by main.py to log them to MLflow
# before training begins (so they are saved even if training crashes).
DEFAULT_CONFIG: dict = {
    "learning_rate": 1e-5,
    "warmup_ratio": 0.06,
    "weight_decay": 0.01,
    "lr_scheduler_type": "cosine",
    "optim": "adamw_torch_fused",
    "bf16": True,
    "label_smoothing_factor": 0.1,
    "max_grad_norm": 1.0,
    "max_len": 512,
    "stride": 128,
    "gradient_accumulation_steps": 1,
    "default_batch_size": 32,
}


def train_stylometry_model(
    split: DataSplit,
    use_sliding_window=True,
    epochs=10,
    batch_size=32,
    save_dir=None,
    results_dir=None,
    input_column: str = "asm-clean-data",
):
    """
    Train CodeBERT for LLM authorship attribution.

    CodeBERT uses the RoBERTa architecture and is loaded with PyTorch SDPA
    attention.

    Returns a dict with trainer, tokenizer, final metrics, saved paths,
    and the TrainingArguments instance for downstream inspection / logging.
    """
    save_dir = save_dir or f"saved_models/{MODEL_TYPE}"
    results_dir = results_dir or f"results/{MODEL_TYPE}"
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    train_df = split.train_df
    val_df = split.val_df
    id2label = split.id2label
    label2id = split.label2id
    num_labels = split.num_labels
    label_encoder = split.label_encoder

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    chunker = DocumentChunker(
        tokenizer, max_len=DEFAULT_CONFIG["max_len"],
        stride=DEFAULT_CONFIG["stride"],
        use_sliding_window=use_sliding_window,
    )
    train_dataset = StylometryDataset(train_df, chunker, input_column, is_training=True)
    val_dataset = StylometryDataset(val_df, chunker, input_column, is_training=False)

    model = RobertaForSequenceClassification.from_pretrained(
        MODEL_ID,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
        attn_implementation="sdpa",
    )
    model = torch.compile(model)

    steps_per_epoch = max(1, len(train_dataset) // (batch_size * DEFAULT_CONFIG["gradient_accumulation_steps"]))
    warmup_steps = int(steps_per_epoch * epochs * DEFAULT_CONFIG["warmup_ratio"])

    training_args = TrainingArguments(
        seed=42,
        data_seed=42,
        output_dir=results_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size * 2,
        gradient_accumulation_steps=DEFAULT_CONFIG["gradient_accumulation_steps"],
        bf16=DEFAULT_CONFIG["bf16"],
        fp16=False,
        optim=DEFAULT_CONFIG["optim"],
        learning_rate=DEFAULT_CONFIG["learning_rate"],
        warmup_steps=warmup_steps,
        lr_scheduler_type=DEFAULT_CONFIG["lr_scheduler_type"],
        weight_decay=DEFAULT_CONFIG["weight_decay"],
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True,
        label_smoothing_factor=DEFAULT_CONFIG["label_smoothing_factor"],
        max_grad_norm=DEFAULT_CONFIG["max_grad_norm"],
        save_total_limit=2,
        logging_steps=100,
        report_to="none",
        remove_unused_columns=False,
        label_names=["labels"],
        dataloader_num_workers=0,
        dataloader_pin_memory=True,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        data_collator=LabelAwarePaddingCollator(tokenizer, pad_to_multiple_of=8),
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=make_compute_metrics(val_dataset.doc_ids),
        callbacks=[MLflowEpochCallback()],
    )

    train_result = trainer.train()
    final_metrics = trainer.evaluate()

    trainer.model = unwrap_compiled(trainer.model)
    trainer.save_model(save_dir)
    tokenizer.save_pretrained(save_dir)
    joblib.dump(label_encoder, os.path.join(save_dir, "label_encoder.joblib"))
    with open(os.path.join(save_dir, "id2label.json"), "w") as f:
        json.dump(id2label, f, indent=2)
    print(f"[{MODEL_TYPE}] Model saved to: {save_dir}")

    return {
        "trainer": trainer,
        "tokenizer": tokenizer,
        "train_result": train_result,
        "final_metrics": final_metrics,
        "training_args": training_args,
        "save_dir": save_dir,
        "model_type": MODEL_TYPE,
        "model_id": MODEL_ID,
        "num_labels": num_labels,
        "id2label": id2label,
        "train_samples": len(train_df),
        "val_samples": len(val_df),
    }
