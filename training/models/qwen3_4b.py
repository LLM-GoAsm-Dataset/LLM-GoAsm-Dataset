"""Qwen3-4B (Qwen/Qwen3-4B) stylometry classifier with LoRA.

Qwen3-4B is a decoder-only causal LM. We attach a sequence-classification
head via AutoModelForSequenceClassification and train only a small set of
LoRA adapters plus the freshly-initialised score head. The configuration
below is tuned for a single RTX 5090 (32 GB VRAM) using bf16, Flash
Attention 2, and gradient checkpointing; everything else follows the same
sliding-window chunking + document-level aggregation pipeline as the other
models in this package.
"""

import os
import json
import joblib
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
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

MODEL_ID = "Qwen/Qwen3-4B"
MODEL_TYPE = "qwen3_4b_lora"


# Suggested (max_len, stride, batch_size, grad_accum) settings for a single
# RTX 5090 (32 GB VRAM) with bf16, LoRA, Flash Attention 2 and gradient
# checkpointing; every row keeps the effective batch size at 16.
#   max_len |  stride | batch | grad_accum | ~peak VRAM
#      512  |    128  |   16  |      1     |  ~10-12 GB
#     2048  |    256  |    4  |      4     |  ~13-15 GB
#     4096  |    512  |    2  |      8     |  ~16-18 GB
#     8192  |   1024  |    1  |     16     |  ~22-26 GB

DEFAULT_CONFIG: dict = {
    # LoRA needs a higher learning rate than full fine-tuning.
    "learning_rate": 2e-4,
    "warmup_ratio": 0.06,
    "weight_decay": 0.01,
    "lr_scheduler_type": "cosine",
    "optim": "adamw_torch_fused",
    "bf16": True,
    "label_smoothing_factor": 0.1,
    "max_grad_norm": 1.0,
    "max_len": 4096,
    "stride": 512,
    "gradient_accumulation_steps": 4,
    "default_batch_size": 4,
    "gradient_checkpointing": True,
    # LoRA
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
}


def train_stylometry_model(
    split: DataSplit,
    use_sliding_window=True,
    epochs=10,
    batch_size=None,
    save_dir=None,
    results_dir=None,
    input_column: str = "asm-clean-data",
):
    """
    Train Qwen3-4B with LoRA for LLM authorship attribution.

    Returns a dict with trainer, tokenizer, final metrics, saved paths,
    and the TrainingArguments instance for downstream inspection / logging.
    """
    save_dir = save_dir or f"saved_models/{MODEL_TYPE}"
    results_dir = results_dir or f"results/{MODEL_TYPE}"
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    batch_size = batch_size or DEFAULT_CONFIG["default_batch_size"]

    train_df = split.train_df
    val_df = split.val_df
    id2label = split.id2label
    label2id = split.label2id
    num_labels = split.num_labels
    label_encoder = split.label_encoder

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True, trust_remote_code=True)
    # Decoder-only LMs ship without a pad token; reuse EOS so padding works in
    # AutoModelForSequenceClassification (which must locate the last real token).
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Right-padding keeps the last-real-token index on an actual token so the
    # pooled logits aren't read off a pad position.
    tokenizer.padding_side = "right"

    chunker = DocumentChunker(
        tokenizer,
        max_len=DEFAULT_CONFIG["max_len"],
        stride=DEFAULT_CONFIG["stride"],
        use_sliding_window=use_sliding_window,
    )
    train_dataset = StylometryDataset(train_df, chunker, input_column, is_training=True)
    val_dataset = StylometryDataset(val_df, chunker, input_column, is_training=False)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
        attn_implementation="flash_attention_2",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    # use_cache is incompatible with gradient checkpointing and irrelevant
    # for classification training.
    model.config.use_cache = False

    peft_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=DEFAULT_CONFIG["lora_r"],
        lora_alpha=DEFAULT_CONFIG["lora_alpha"],
        lora_dropout=DEFAULT_CONFIG["lora_dropout"],
        target_modules="all-linear",
        # The classification head is freshly initialised; train it fully
        # alongside the LoRA adapters rather than via a low-rank update.
        modules_to_save=["score"],
    )

    # Required so gradients can flow through the frozen base model when using
    # gradient checkpointing on top of a PEFT-wrapped model.
    if DEFAULT_CONFIG["gradient_checkpointing"]:
        model.enable_input_require_grads()

    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    training_args = TrainingArguments(
        seed=42,
        data_seed=42,
        output_dir=results_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=DEFAULT_CONFIG["gradient_accumulation_steps"],
        gradient_checkpointing=DEFAULT_CONFIG["gradient_checkpointing"],
        gradient_checkpointing_kwargs={"use_reentrant": False},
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
        remove_unused_columns=False,
        label_names=["labels"],
        dataloader_num_workers=4,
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

    # The PEFT trainer saves only the adapter weights + score head, keeping the
    # on-disk footprint small and reload fast.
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
