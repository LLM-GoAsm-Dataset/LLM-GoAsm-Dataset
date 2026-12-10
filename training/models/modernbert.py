"""ModernBERT (answerdotai/ModernBERT-base) stylometry classifier with LoRA.

ModernBERT supports sequences up to 8 192 tokens and uses rotary positional
embeddings (RoPE), making it well-suited for long assembly code listings.
The standard StylometryDataset is reused; no global-attention bookkeeping is
needed because ModernBERT uses dense attention throughout.
"""

import os
import json
import joblib
import torch
from transformers import (
    AutoTokenizer,
    ModernBertForSequenceClassification,
    Trainer,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, TaskType

from utils import (
    DataSplit,
    LabelAwarePaddingCollator,
    make_compute_metrics,
    DocumentChunker,
    StylometryDataset,
    MLflowEpochCallback,
)

MODEL_ID = "answerdotai/ModernBERT-base"
MODEL_TYPE = "modernbert_lora"

DEFAULT_CONFIG: dict = {
    # LoRA needs a higher learning rate than full fine-tuning (2e-5).
    "learning_rate": 2e-4,
    "warmup_ratio": 0.06,
    "weight_decay": 0.01,
    "lr_scheduler_type": "cosine",
    "optim": "adamw_torch_fused",
    "bf16": True,
    "label_smoothing_factor": 0.1,
    "max_grad_norm": 1.0,
    "max_len": 8192,
    "stride": 512,
    "gradient_accumulation_steps": 8,
    "default_batch_size": 4,
}


def train_stylometry_model(
    split: DataSplit,
    use_sliding_window=True,
    epochs=10,
    batch_size=5,
    save_dir=None,
    results_dir=None,
    input_column: str = "asm-clean-data",
):
    """
    Train ModernBERT with LoRA for LLM authorship attribution.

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
        tokenizer,
        max_len=DEFAULT_CONFIG["max_len"],
        stride=DEFAULT_CONFIG["stride"],
        use_sliding_window=use_sliding_window,
    )
    train_dataset = StylometryDataset(train_df, chunker, input_column, is_training=True)
    val_dataset = StylometryDataset(val_df, chunker, input_column, is_training=False)

    model = ModernBertForSequenceClassification.from_pretrained(
        MODEL_ID,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
        attn_implementation="flash_attention_2",
        torch_dtype=torch.bfloat16,
    )

    # LoRA adapters on every linear layer; only these and the head are trained.
    peft_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules="all-linear",
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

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
        warmup_ratio=DEFAULT_CONFIG["warmup_ratio"],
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
        logging_dir=f"{results_dir}/logs",
        logging_steps=100,
        report_to="none",
        # The Trainer's signature-based column filtering does not recognise the
        # PEFT-wrapped model and would drop every input column.
        remove_unused_columns=False,
        label_names=["labels"],
        dataloader_num_workers=8,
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

    # Only the LoRA adapter weights and the classification head are saved.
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