"""Shared utilities: data preparation, splitting, chunking, and metrics."""

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, List, Dict

import torch
import mlflow
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase, TrainerCallback


@dataclass
class LabelAwarePaddingCollator:
    """Pads input_ids/attention_mask and handles labels separately.

    DataCollatorWithPadding passes labels through tokenizer.pad(), which
    may drop or corrupt scalar label values. This collator extracts labels
    before padding and re-attaches them as a plain LongTensor.

    Use together with remove_unused_columns=False in TrainingArguments when
    torch.compile() is applied to the model (compile changes the model type,
    breaking the Trainer's signature-based column detection).
    """
    tokenizer: PreTrainedTokenizerBase
    pad_to_multiple_of: int = 8

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        labels = [f.pop("labels") for f in features]
        batch = self.tokenizer.pad(
            features,
            padding="longest",
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors="pt",
        )
        batch["labels"] = torch.tensor(labels, dtype=torch.long)
        for feat, label in zip(features, labels):
            feat["labels"] = label
        return batch


def unwrap_compiled(model):
    """Return the original module behind a torch.compile() wrapper.

    torch.compile() returns an OptimizedModule holding the real model as
    _orig_mod, so every key of a checkpoint saved through the wrapper is
    prefixed with "_orig_mod.".  from_pretrained() cannot match those keys:
    it matches nothing, reports the mismatch only in a load report, and
    hands back a randomly initialised model.  Always unwrap before saving.
    """
    return getattr(model, "_orig_mod", model)


# ---------------------------------------------------------------------------
# Data preparation & splitting
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).resolve().parents[1]

# One row per generated program, with all four representations as columns.
DATASET_PATH = _REPO_ROOT / "datasets" / "llm-goasm-dataset.jsonl"

# Representation name -> dataset column holding its text.
REPRESENTATIONS = {
    "source_code": "go-code-data",
    "source_linked_asm": "asm-base-data",
    "simplified_asm": "asm-clean-data",
    "nonopt_simplified_asm": "asm-noopt-data",
}

# One exclusion list for every representation: a program is dropped from the
# source code and from all three assembly variants when its simplified
# assembly is empty or shorter than `min_tokens` bert-base-cased tokens. The
# short or empty samples of the other assembly variants are a subset of this
# list, so every representation keeps the same programs and the same split.
EXCLUSION_COLUMN = REPRESENTATIONS["simplified_asm"]
SAMPLE_KEY = ("prompt", "modifier", "model")


def load_dataset(path: Path = DATASET_PATH) -> pd.DataFrame:
    """Read the JSONL dataset into a DataFrame."""
    with open(path, encoding="utf-8") as fh:
        return pd.DataFrame([json.loads(line) for line in fh])


def _is_empty(text) -> bool:
    """True for missing text or text without any alphanumeric character."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return True
    return re.search(r"[a-zA-Z0-9]", str(text).replace("\x00", "")) is None


@lru_cache(maxsize=None)
def common_exclusion_keys(min_tokens: int = 100) -> frozenset:
    """Keys (SAMPLE_KEY) of the programs excluded from every representation.

    With min_tokens <= 0 only the programs without assembly are excluded.
    """
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("bert-base-cased", use_fast=True)
    excluded = set()
    with open(DATASET_PATH, encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            text = row.get(EXCLUSION_COLUMN)
            if _is_empty(text) or min_tokens > 0 and len(tokenizer(
                str(text).replace("\x00", ""), add_special_tokens=True, truncation=False,
            )["input_ids"]) < min_tokens:
                excluded.add(tuple(row[k] for k in SAMPLE_KEY))
    return frozenset(excluded)


@dataclass
class DataSplit:
    """Holds the pre-computed train/val split shared by all model runs."""
    train_df: pd.DataFrame
    val_df: pd.DataFrame
    id2label: dict
    label2id: dict
    num_labels: int
    label_encoder: LabelEncoder


def prepare_and_split(
    df: pd.DataFrame,
    target_models: list,
    val_size: float = 0.2,
    min_tokens: int = 100,
    random_state: int = 42,
    input_column: str = "asm-clean-data",
) -> DataSplit:
    """
    Filter, encode labels, and split once.  Pass the returned DataSplit to
    every model's train_stylometry_model() so all models train and evaluate
    on the exact same rows.

    The length filter is the common exclusion list (common_exclusion_keys),
    not a filter on `input_column`, so every representation keeps the same
    programs and therefore gets the same prompt-grouped split.
    """
    df_filtered = df[df["model"].isin(target_models)].copy()

    excluded = common_exclusion_keys(min_tokens)
    keys = pd.Series(list(zip(*(df_filtered[k] for k in SAMPLE_KEY))), index=df_filtered.index)
    initial_count = len(df_filtered)
    df_filtered = df_filtered[~keys.isin(excluded)]
    print(
        f"[*] Dropped {initial_count - len(df_filtered)} samples on the common exclusion list "
        f"(simplified assembly empty or < {min_tokens} tokens). Remaining: {len(df_filtered)}"
    )

    empty = df_filtered[input_column].map(_is_empty)
    if empty.any():
        # Does not happen with the four datasets of the paper. Dropping these
        # rows would break the shared program set, so stop instead.
        raise ValueError(
            f"{int(empty.sum())} samples have an empty '{input_column}' but are not on the "
            "common exclusion list"
        )
    df_filtered[input_column] = df_filtered[input_column].astype(str).str.replace(r'\x00', '', regex=True)

    encoder = LabelEncoder()
    df_filtered["model_class"] = encoder.fit_transform(df_filtered["model"])
    id2label = {i: lbl for i, lbl in enumerate(encoder.classes_)}
    label2id = {lbl: i for i, lbl in enumerate(encoder.classes_)}
    num_labels = len(encoder.classes_)
    print(f"[*] Classes ({num_labels}): {list(encoder.classes_)}")

    train_df, val_df, _ = get_dataframes(df_filtered, val_size=val_size, random_state=random_state)

    print(f"[*] Split (random_state={random_state}): train={len(train_df)}  val={len(val_df)}")
    return DataSplit(
        train_df=train_df,
        val_df=val_df,
        id2label=id2label,
        label2id=label2id,
        num_labels=num_labels,
        label_encoder=encoder,
    )


def get_dataframes(df, val_size=0.2, test_size=0.0, random_state=42):
    """
    Train / Val / Test split using GroupShuffleSplit on the 'prompt' column
    to prevent prompt-level data leakage.
    """
    if test_size > 0:
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        train_val_idx, test_idx = next(splitter.split(df, groups=df["prompt"]))
        train_val_df = df.iloc[train_val_idx]
        test_df = df.iloc[test_idx].copy()
    else:
        train_val_df = df
        test_df = pd.DataFrame(columns=df.columns)

    if val_size > 0:
        relative_val_size = val_size / (1 - test_size)
        splitter = GroupShuffleSplit(
            n_splits=1, test_size=relative_val_size, random_state=random_state
        )
        train_idx, val_idx = next(
            splitter.split(train_val_df, groups=train_val_df["prompt"])
        )
        train_df = train_val_df.iloc[train_idx].copy()
        val_df = train_val_df.iloc[val_idx].copy()
    else:
        train_df = train_val_df.copy()
        val_df = pd.DataFrame(columns=df.columns)

    return train_df, val_df, test_df


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def make_compute_metrics(doc_ids, agg="mean"):
    """
    Returns a compute_metrics function compatible with HuggingFace Trainer.
    Aggregates chunk-level logits to document level before computing scores.
    """
    doc_ids_arr = np.asarray(doc_ids)

    def compute_metrics(eval_pred):
        logits, labels = eval_pred.predictions, eval_pred.label_ids
        # torch.compile wraps outputs in a tuple; unwrap if needed
        if isinstance(logits, tuple):
            logits = logits[0]
        uniq = np.unique(doc_ids_arr)
        doc_logits, doc_labels = [], []

        for d in uniq:
            idxs = np.where(doc_ids_arr == d)[0]
            dl = (
                logits[idxs].mean(axis=0)
                if agg == "mean"
                else logits[idxs].max(axis=0)
            )
            doc_logits.append(dl)
            doc_labels.append(int(labels[idxs[0]]))

        doc_preds = np.argmax(np.array(doc_logits), axis=1)
        doc_labels_arr = np.array(doc_labels)
        p, r, f1, _ = precision_recall_fscore_support(
            doc_labels_arr, doc_preds, average="weighted", zero_division=0
        )
        return {
            "accuracy": accuracy_score(doc_labels_arr, doc_preds),
            "f1": f1,
            "precision": p,
            "recall": r,
        }

    return compute_metrics


# ---------------------------------------------------------------------------
# Chunker & Dataset
# ---------------------------------------------------------------------------

class DocumentChunker:
    """Tokenises texts with a sliding window, producing overlapping chunks."""

    def __init__(self, tokenizer, max_len: int, stride: int, use_sliding_window: bool = True):
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.stride = stride
        self.use_sliding_window = use_sliding_window

    def process(self, texts, return_tensors=False):
        enc = self.tokenizer(
            texts,
            add_special_tokens=True,
            truncation=True,
            max_length=self.max_len,
            stride=self.stride if self.use_sliding_window else 0,
            return_overflowing_tokens=self.use_sliding_window,
            return_attention_mask=True,
            return_token_type_ids=False,
            padding="longest" if return_tensors else False,
            return_tensors="pt" if return_tensors else None,
        )
        return enc


class StylometryDataset(Dataset):
    """
    Dataset that pre-tokenises documents into sliding-window chunks.
    doc_ids tracks which chunk belongs to which original document so
    predictions can be aggregated at evaluation time.
    """

    def __init__(
        self,
        dataframe,
        chunker: DocumentChunker,
        input_feature: str,
        extra_fields: dict | None = None,
        max_chunks_per_doc: int | None = None,
        seed: int = 42,
        is_training: bool = True,
    ):
        """
        Args:
            extra_fields: optional dict of {field_name: pad_value} for extra
                          per-chunk fields (e.g. global_attention_mask for Longformer).
                          Derived classes build these from the base enc dict.
        """
        self.df = dataframe.reset_index(drop=True)
        self.chunker = chunker
        self.input_feature = input_feature
        self.extra_fields = extra_fields or {}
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
                item = {
                    "input_ids": input_ids_list[ci],
                    "attention_mask": attn_list[ci],
                    "labels": label,
                }
                self.features.append(item)
                self.doc_ids.append(doc_id)
                self.labels.append(label)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx]


# ---------------------------------------------------------------------------
# MLflow callback
# ---------------------------------------------------------------------------

class MLflowEpochCallback(TrainerCallback):
    """
    Logs every train/eval metric emitted by the Trainer directly to the
    currently active MLflow run.  Works independently of HuggingFace's own
    MLflow integration so it is compatible with MLflow 3.x.
    """

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not state.is_world_process_zero or not logs:
            return
        run = mlflow.active_run()
        if run is None:
            return
        metrics = {
            k: float(v)
            for k, v in logs.items()
            if isinstance(v, (int, float))
        }
        if metrics:
            mlflow.log_metrics(metrics, step=state.global_step)
