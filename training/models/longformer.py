"""Longformer (allenai/longformer-base-4096) stylometry classifier.

Longformer supports documents up to 4096 tokens and uses a combination of
local sliding-window attention and global attention. The CLS token receives
global attention to aggregate the full sequence for classification.
"""

import os
import json
import joblib
import torch
import numpy as np
from torch.utils.data import Dataset
from transformers import (
    LongformerTokenizer,
    LongformerForSequenceClassification,
    Trainer,
    TrainingArguments,
)
from utils import (
    DataSplit,
    make_compute_metrics,
    DocumentChunker,
    MLflowEpochCallback,
    unwrap_compiled,
)

MODEL_ID = "allenai/longformer-base-4096"
MODEL_TYPE = "longformer"

# All hyperparameters in one place – used by main.py to log them to MLflow
# before training begins (so they are saved even if training crashes).
DEFAULT_CONFIG: dict = {
    "learning_rate": 3e-5,
    "warmup_ratio": 0.04,
    "weight_decay": 0.005,
    "lr_scheduler_type": "cosine",
    "optim": "adamw_torch_fused",
    "bf16": True,
    "label_smoothing_factor": 0.05,
    "max_grad_norm": 1.5,
    "max_len": 4096,
    "stride": 512,
    "gradient_accumulation_steps": 16,
    "default_batch_size": 2,
}


# ---------------------------------------------------------------------------
# Longformer-specific dataset and collator
# ---------------------------------------------------------------------------

class LongformerStylometryDataset(Dataset):
    """
    Like StylometryDataset but adds a global_attention_mask that marks the
    CLS token (position 0) with global attention, as required by Longformer.
    """

    def __init__(
        self,
        dataframe,
        chunker: DocumentChunker,
        input_feature: str,
        max_chunks_per_doc: int | None = None,
        seed: int = 42,
        is_training: bool = True,
    ):
        self.df = dataframe.reset_index(drop=True)
        self.chunker = chunker
        self.input_feature = input_feature
        self.max_chunks_per_doc = max_chunks_per_doc
        self.is_training = is_training
        self.rng = np.random.default_rng(seed)

        self.features = []
        self.doc_ids = []
        self.labels = []

        for doc_id, row in self.df.iterrows():
            text = str(row[self.input_feature])
            label = int(row["model_class"])

            enc = self.chunker.process([text], return_tensors=False)
            input_ids_list = enc["input_ids"]
            attn_list = enc["attention_mask"]

            n_chunks = len(input_ids_list)
            chunk_indices = np.arange(n_chunks)

            if (
                self.is_training
                and self.max_chunks_per_doc is not None
                and n_chunks > self.max_chunks_per_doc
            ):
                chunk_indices = self.rng.choice(
                    chunk_indices, size=self.max_chunks_per_doc, replace=False
                )

            for ci in chunk_indices:
                chunk_ids = input_ids_list[ci]
                global_attn = [0] * len(chunk_ids)
                if global_attn:
                    global_attn[0] = 1  # CLS token gets global attention

                self.features.append(
                    {
                        "input_ids": chunk_ids,
                        "attention_mask": attn_list[ci],
                        "global_attention_mask": global_attn,
                        "labels": label,
                    }
                )
                self.doc_ids.append(doc_id)
                self.labels.append(label)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx]


class LongformerDataCollator:
    """
    Dynamic-padding collator that also handles the variable-length
    global_attention_mask field that Longformer requires.
    """

    def __init__(self, tokenizer, pad_to_multiple_of: int = 8):
        self.tokenizer = tokenizer
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, features):
        features = [f.copy() for f in features]
        labels = [f.pop("labels") for f in features]
        global_masks = [f.pop("global_attention_mask") for f in features]

        batch = self.tokenizer.pad(
            features,
            padding="longest",
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors="pt",
        )

        max_len = batch["input_ids"].shape[1]
        global_masks_padded = [m + [0] * (max_len - len(m)) for m in global_masks]

        batch["global_attention_mask"] = torch.tensor(global_masks_padded, dtype=torch.long)
        batch["labels"] = torch.tensor(labels, dtype=torch.long)
        return batch


# ---------------------------------------------------------------------------
# Training entry point
# ---------------------------------------------------------------------------

def train_stylometry_model(
    split: DataSplit,
    use_sliding_window=True,
    epochs=10,
    batch_size=2,
    save_dir=None,
    results_dir=None,
    input_column: str = "asm-clean-data",
):
    """
    Train Longformer for LLM authorship attribution.

    Effective batch size = batch_size * gradient_accumulation_steps = 2 * 16 = 32.
    The small per-device batch is necessary because each sample can be up to 4096 tokens.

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

    tokenizer = LongformerTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    chunker = DocumentChunker(
        tokenizer, max_len=DEFAULT_CONFIG["max_len"],
        stride=DEFAULT_CONFIG["stride"],
        use_sliding_window=use_sliding_window,
    )

    train_dataset = LongformerStylometryDataset(train_df, chunker, input_column, is_training=True)
    val_dataset = LongformerStylometryDataset(val_df, chunker, input_column, is_training=False)

    model = LongformerForSequenceClassification.from_pretrained(
        MODEL_ID,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
    )
    model = torch.compile(model)

    training_args = TrainingArguments(
        seed=42,
        data_seed=42,
        output_dir=results_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=DEFAULT_CONFIG["gradient_accumulation_steps"],
        per_device_eval_batch_size=batch_size * 2,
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
        dataloader_num_workers=0,
        dataloader_pin_memory=True,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        data_collator=LongformerDataCollator(tokenizer, pad_to_multiple_of=8),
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
