"""CodeT5+ (Salesforce/codet5p-770m) stylometry classifier.

Uses only the encoder from CodeT5+, adds a classification head on top, and
saves the full state dict (not a HuggingFace model dir) because the custom
wrapper is not a PreTrainedModel subclass.
"""

import os
import json
import joblib
import torch
from torch.nn import CrossEntropyLoss
from transformers import (
    AutoTokenizer,
    T5EncoderModel,
    Trainer,
    TrainingArguments,
    PreTrainedTokenizerFast
)
from transformers.modeling_outputs import SequenceClassifierOutput
from utils import (
    DataSplit,
    LabelAwarePaddingCollator,
    make_compute_metrics,
    DocumentChunker,
    StylometryDataset,
    MLflowEpochCallback,
    unwrap_compiled,
)

MODEL_ID = "Salesforce/codet5p-770m"
TOKENIZER_ID = "Salesforce/codet5-base"  # compatible tokenizer
MODEL_TYPE = "codet5"

# All hyperparameters in one place – used by main.py to log them to MLflow
# before training begins (so they are saved even if training crashes).
DEFAULT_CONFIG: dict = {
    "learning_rate": 5e-5,
    "warmup_ratio": 0.1,
    "weight_decay": 0.01,
    "lr_scheduler_type": "cosine",
    "optim": "adamw_torch_fused",
    "bf16": True,
    "label_smoothing_factor": 0.1,
    "max_grad_norm": 1.0,
    "max_len": 512,
    "stride": 128,
    "gradient_accumulation_steps": 2,
    "default_batch_size": 16,
}

# Compatibility patch: with transformers 5, loading the Salesforce/codet5-base
# tokenizer passes non-list / non-string values to _add_tokens and fails with
# "TypeError: Input must be a List[Union[str, AddedToken]]". The patch
# normalises the argument to a list and keeps only str / AddedToken entries.
_orig_add_tokens = PreTrainedTokenizerFast._add_tokens


def _patched_add_tokens(self, new_tokens, special_tokens=False):
    if isinstance(new_tokens, dict):
        new_tokens = list(new_tokens.keys())
    elif not isinstance(new_tokens, list):
        new_tokens = [new_tokens]

    valid_tokens = [
        t for t in new_tokens
        if isinstance(t, str) or type(t).__name__ == "AddedToken"
    ]

    return _orig_add_tokens(self, valid_tokens, special_tokens=special_tokens)


PreTrainedTokenizerFast._add_tokens = _patched_add_tokens


# ---------------------------------------------------------------------------
# Custom classifier wrapping the T5 encoder
# ---------------------------------------------------------------------------

class CodeT5Classifier(torch.nn.Module):
    """
    Encoder-only CodeT5+ with a two-layer classification head.

    Architecture:
        T5EncoderModel -> masked mean pooling -> Linear(d_model, 768)
        -> Tanh -> Dropout -> Linear(768, num_labels)
    """

    def __init__(self, pretrained_encoder: T5EncoderModel, num_labels: int):
        super().__init__()
        self.num_labels = num_labels
        self.config = pretrained_encoder.config
        self.encoder = pretrained_encoder
        hidden_dim = pretrained_encoder.config.d_model
        self.pre_classifier = torch.nn.Linear(hidden_dim, 768, dtype=torch.bfloat16)
        self.activation = torch.nn.Tanh()
        self.dropout = torch.nn.Dropout(0.2)
        self.classifier = torch.nn.Linear(768, num_labels, dtype=torch.bfloat16)
        self.loss_fn = CrossEntropyLoss()

    def _masked_mean_pool(self, last_hidden_state, attention_mask):
        mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
        summed = (last_hidden_state * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1)
        return summed / counts

    def forward(self, input_ids, attention_mask, labels=None, **kwargs):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = self._masked_mean_pool(outputs.last_hidden_state, attention_mask)
        pooled = self.dropout(pooled)
        pooled = self.pre_classifier(pooled)
        pooled = self.activation(pooled)
        pooled = self.dropout(pooled)
        logits = self.classifier(pooled)

        loss = None
        if labels is not None:
            loss = self.loss_fn(logits.float(), labels)

        return SequenceClassifierOutput(loss=loss, logits=logits)


# ---------------------------------------------------------------------------
# Training entry point
# ---------------------------------------------------------------------------

class CustomTrainer(Trainer):
    """Trainer that checkpoints the plain state dict (pytorch_model.bin).

    CodeT5Classifier is not a PreTrainedModel, so save_pretrained() is not
    available for the per-epoch checkpoints in results_dir.
    """

    def save_model(self, output_dir=None, _internal_call=False):
        if output_dir is None:
            output_dir = self.args.output_dir
        os.makedirs(output_dir, exist_ok=True)
        state_dict = unwrap_compiled(self.model).state_dict()
        torch.save(state_dict, os.path.join(output_dir, "pytorch_model.bin"))


def train_stylometry_model(
    split: DataSplit,
    use_sliding_window=True,
    epochs=10,
    batch_size=16,
    save_dir=None,
    results_dir=None,
    input_column: str = "asm-clean-data",
):
    """
    Train CodeT5+ encoder for LLM authorship attribution.

    Saves to save_dir the final model as model_state.pt, plus the tokenizer
    files, label_encoder.joblib and classifier_config.json (everything needed
    to reload the model and run inference). Per-epoch checkpoints go to
    results_dir as pytorch_model.bin (see CustomTrainer).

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

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_ID)
    chunker = DocumentChunker(
        tokenizer, max_len=DEFAULT_CONFIG["max_len"],
        stride=DEFAULT_CONFIG["stride"],
        use_sliding_window=use_sliding_window,
    )
    train_dataset = StylometryDataset(train_df, chunker, input_column, is_training=True)
    val_dataset = StylometryDataset(val_df, chunker, input_column, is_training=False)

    print(f"[{MODEL_TYPE}] Loading encoder from {MODEL_ID} ...")
    T5EncoderModel._keys_to_ignore_on_load_unexpected = ["decoder.*"]
    encoder_model = T5EncoderModel.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16)
    model = CodeT5Classifier(encoder_model, num_labels=num_labels)
    model = torch.compile(model)

    training_args = TrainingArguments(
        seed=42,
        data_seed=42,
        output_dir=results_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=DEFAULT_CONFIG["gradient_accumulation_steps"],
        per_device_eval_batch_size=batch_size,
        bf16=DEFAULT_CONFIG["bf16"],
        fp16=False,
        optim=DEFAULT_CONFIG["optim"],
        learning_rate=DEFAULT_CONFIG["learning_rate"],
        warmup_ratio=DEFAULT_CONFIG["warmup_ratio"],
        lr_scheduler_type=DEFAULT_CONFIG["lr_scheduler_type"],
        weight_decay=DEFAULT_CONFIG["weight_decay"],
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        load_best_model_at_end=False,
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
        dataloader_pin_memory=True
    )

    trainer = CustomTrainer(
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

    # Custom save: state dict + tokenizer + label encoder + classifier config
    torch.save(
        unwrap_compiled(trainer.model).state_dict(),
        os.path.join(save_dir, "model_state.pt"),
    )
    tokenizer.save_pretrained(save_dir)
    joblib.dump(label_encoder, os.path.join(save_dir, "label_encoder.joblib"))
    classifier_config = {
        "base_model": MODEL_ID,
        "tokenizer_id": TOKENIZER_ID,
        "num_labels": num_labels,
        "id2label": id2label,
        "label2id": label2id,
        "chunk_max_len": DEFAULT_CONFIG["max_len"],
        "chunk_stride": DEFAULT_CONFIG["stride"],
    }
    with open(os.path.join(save_dir, "classifier_config.json"), "w") as f:
        json.dump(classifier_config, f, indent=2)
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
