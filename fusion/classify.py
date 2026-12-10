"""
Hybrid lexical-contextual fusion: TF-IDF features + a fine-tuned encoder
========================================================================
Combines the term-frequency (TF-IDF without IDF) representation used by the
classical classifiers with the output of a fine-tuned transformer encoder
(BERT, CodeBERT or CodeT5) and compares the result with either source alone.

Feature-level conditions, each evaluated with KNN, Random Forest, Linear SVM,
XGBoost and Logistic Regression:

  1. tfidf_only          - TF-IDF vector alone
  2. embedding_only      - the encoder's pooled embedding alone
  3. concat_fusion       - TF-IDF concatenated with the pooled embedding
  4. logit_stack_fusion  - TF-IDF concatenated with the encoder's class
                           probabilities

Decision-level condition:

  5. soft_vote_fusion    - w * P_tfidf + (1 - w) * P_encoder, where P_tfidf
                           comes from XGBoost on TF-IDF features

All conditions use the shared prompt-grouped split of
training/utils.prepare_and_split. For assembly the encoder is applied with
the same sliding window as in training and chunk outputs are mean-pooled per
document; source code is encoded in a single truncated pass. Extracted
features are cached in results/features/, keyed by representation, backbone
and MLflow run id.

The fusion table of the paper (two-fold cross-fitted weights, McNemar test,
25 repeated splits) is produced by twofold_fusion.py, which reuses the
feature cache written here.

Requirements
------------
The encoder must have been trained locally with training/main.py: its
checkpoint is read from training/saved_models/<representation>/<backbone>/
and must load with every key matched. The matching MLflow run is looked up
by run name and representation.

Usage:
    cd fusion
    python classify.py --backbone codet5 --representation simplified_asm
    python classify.py --backbone bert --representation source_code --skip-feature-conditions
"""

from __future__ import annotations

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

# Defaults; both can be overridden on the command line.
BACKBONE: str = "bert"          # "bert", "codebert" or "codet5"
REPRESENTATION: str = "simplified_asm"

# The representations evaluated in the paper, keyed by the name the training
# pipeline stores their checkpoints under (their dataset columns are in
# utils.REPRESENTATIONS). The sliding-window flag matches how each
# representation was trained: source code without it, assembly with it.
REPRESENTATIONS: dict[str, dict] = {
    "source_code": {"sliding_window": False, "label": "Go Source Code"},
    "simplified_asm": {"sliding_window": True, "label": "Simplified Source-Linked Assembly"},
    "nonopt_simplified_asm": {"sliding_window": True,
                              "label": "Non-Optimized Simplified Source-Linked Assembly"},
    "source_linked_asm": {"sliding_window": True, "label": "Source-Linked Assembly"},
}

# ─────────────────────────────────────────────────────────────────────────────

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

import mlflow
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

_HERE = Path(__file__).resolve().parent
_TRAINING_DIR = _HERE.parent / "training"
_MLRUNS_DIR = _TRAINING_DIR / "mlruns"
_SAVED_MODELS_DIR = _TRAINING_DIR / "saved_models"
_RESULTS_DIR = _HERE / "results"

sys.path.insert(0, str(_TRAINING_DIR))
# The same dataset, split and chunking as in training.
from utils import DATASET_PATH, DocumentChunker, prepare_and_split  # noqa: E402
from utils import REPRESENTATIONS as REPRESENTATION_COLUMNS  # noqa: E402
from utils import load_dataset as _read_dataset  # noqa: E402

_REPR = REPRESENTATIONS[REPRESENTATION]
INPUT_COLUMN: str = REPRESENTATION_COLUMNS[REPRESENTATION]

EXPERIMENT_NAME = "go_stylometry"

TARGET_MODELS: list[str] = [
    "openai_gpt-5-mini",
    "google_gemini-2__5-flash",
    "qwen_qwen3-coder",
    "meta-llama_llama-4-scout",
    "x-ai_grok-code-fast-1",
]

# Length threshold of the common exclusion list (utils.common_exclusion_keys).
MIN_TOKEN_COUNT = 100

# Same TF-IDF / classifier configuration as training/models/ml.py, so
# tfidf_only reproduces the classical-ML results.
TFIDF_CONFIG = {
    "max_features": 1000,
    "ngram_range": (1, 1),
    "use_idf": False,
    "token_pattern": r"(?u)\b\w+\b",
}

MAX_LEN = 512
STRIDE = 128
BATCH_SIZE = 16

# Assembly samples are much longer than 512 tokens, so they are chunked with the
# training sliding window and pooled per document, as utils.make_compute_metrics
# does at evaluation time.
USE_SLIDING_WINDOW_FEATURES = _REPR["sliding_window"]

# The four feature-level conditions take ~8 minutes (LinearSVC alone ~4).
# Set to False (or pass --skip-feature-conditions) to run only the soft vote.
RUN_FEATURE_CONDITIONS = True

# Number of random blend/report splits over which the soft-vote gain is averaged.
N_SOFT_VOTE_REPEATS = 25


# ─────────────────────────────────────────────────────────────────────────────
# MLflow run resolution
# ─────────────────────────────────────────────────────────────────────────────

def _train_command(model_type: str) -> str:
    sw_flag = " --sliding-window" if _REPR["sliding_window"] else ""
    return (f"cd training && python main.py --models {model_type} "
            f"--representation {REPRESENTATION}{sw_flag}")


def resolve_run(backbone: str) -> dict:
    """
    Find the MLflow run of `backbone` trained on the selected representation.

    The most recent match is used, because each new run for a
    (representation, model) pair overwrites the checkpoint on disk.
    """
    mlflow.set_tracking_uri(_MLRUNS_DIR.as_uri())

    results = mlflow.search_runs(
        experiment_names=[EXPERIMENT_NAME],
        filter_string=(f"tags.mlflow.runName = '{backbone}' "
                       f"and tags.representation = '{REPRESENTATION}'"),
        order_by=["attributes.start_time DESC"],
    )
    if results.empty:
        sys.exit(
            f"[ERROR] No MLflow run found for backbone={backbone!r} on "
            f"representation={REPRESENTATION!r}.\n"
            f"        Train it first: {_train_command(backbone)}"
        )
    best_row = results.iloc[0]
    run_id = best_row["run_id"]
    run = mlflow.get_run(run_id)
    model_type = run.data.tags.get("mlflow.runName", "")
    max_len = int(run.data.params.get("hp_max_len", MAX_LEN))
    stride = int(run.data.params.get("hp_stride", STRIDE))
    best_acc = run.data.metrics.get("best_accuracy", float("nan"))

    saved_dir = _SAVED_MODELS_DIR / REPRESENTATION / model_type
    # CodeT5 stores a bare state dict under its own name rather than a
    # HuggingFace-format checkpoint.
    weight_file = next(
        (saved_dir / name for name in ("model.safetensors", "model_state.pt", "pytorch_model.bin")
         if (saved_dir / name).exists()),
        None,
    )
    if weight_file is None:
        sys.exit(
            f"[ERROR] MLflow run {run_id[:8]}... matches, but its checkpoint is "
            f"missing on disk (expected {saved_dir}).\n"
            f"        MLflow stores metrics and hyperparameters only, not the "
            f"weights - train the model locally:\n"
            f"        {_train_command(model_type)}"
        )

    print(f"[*] MLflow run     : {run_id}")
    print(f"    model_type     : {model_type}")
    print(f"    max_len        : {max_len}  (stride {stride})")
    print(f"    best_accuracy  : {best_acc:.4f}  (document-level accuracy reported by the Trainer)")
    print(f"    checkpoint     : {saved_dir}\n")

    return {
        "run_id": run_id,
        "model_type": model_type,
        "max_len": max_len,
        "stride": stride,
        "saved_dir": saved_dir,
        "weight_file": weight_file,
        "reference_accuracy": float(best_acc),
    }


def fetch_tfidf_only_reference() -> dict[str, float]:
    """Best classical-ML (TF-IDF only) MLflow result on this representation,
    printed as a reference next to the fusion results."""
    mlflow.set_tracking_uri(_MLRUNS_DIR.as_uri())
    results = mlflow.search_runs(
        experiment_names=[EXPERIMENT_NAME],
        filter_string=f"tags.representation = '{REPRESENTATION}'",
        order_by=["metrics.best_accuracy DESC"],
    )
    if results.empty:
        return {}
    classical_names = {"knn", "rf", "svm", "xgb", "lr"}
    results = results[results["tags.mlflow.runName"].isin(classical_names)]
    if results.empty:
        return {}
    best = results.iloc[0]
    return {
        "run_name": best.get("tags.mlflow.runName", "?"),
        "accuracy": float(best.get("metrics.best_accuracy", float("nan"))),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────────────

def load_dataset(path: Path = DATASET_PATH) -> pd.DataFrame:
    if not path.exists():
        sys.exit(f"[ERROR] Dataset not found: {path.resolve()}")
    df = _read_dataset(path)
    print(f"[*] Dataset loaded: {df.shape}  ({path.name})")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Backbone: one forward pass of the fine-tuned classifier gives both the
# pooled embedding and the class probabilities.
# ─────────────────────────────────────────────────────────────────────────────

def _normalise_checkpoint_keys(state_dict: dict) -> dict:
    """
    Map checkpoint keys to the names of a freshly constructed model.

    A model saved through a torch.compile() wrapper has every key prefixed
    with "_orig_mod."; without stripping it, from_pretrained() matches no key
    and silently returns a randomly initialised model. LayerNorm gamma/beta
    are the legacy bert-base-cased names for weight/bias.
    """
    renamed = {}
    for key, value in state_dict.items():
        key = key.removeprefix("_orig_mod.")
        key = key.replace("LayerNorm.gamma", "LayerNorm.weight")
        key = key.replace("LayerNorm.beta", "LayerNorm.bias")
        renamed[key] = value
    return renamed


def _load_codet5_backbone(run_info: dict):
    """
    CodeT5 is not a HuggingFace classification model: training wraps a T5
    encoder in the custom CodeT5Classifier head and saves a bare state dict,
    so it has to be rebuilt from that class rather than from_pretrained().
    """
    from transformers import AutoTokenizer, T5EncoderModel
    from models.codet5 import MODEL_ID, TOKENIZER_ID, CodeT5Classifier

    saved_dir = run_info["saved_dir"]

    config_path = saved_dir / "classifier_config.json"
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as fh:
            cfg = json.load(fh)
    else:
        cfg = {}
    base_model = cfg.get("base_model", MODEL_ID)
    tokenizer_id = cfg.get("tokenizer_id", TOKENIZER_ID)
    num_labels = int(cfg.get("num_labels", len(TARGET_MODELS)))

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_id, use_fast=True)
    encoder = T5EncoderModel.from_pretrained(base_model, torch_dtype=torch.bfloat16)
    model = CodeT5Classifier(encoder, num_labels=num_labels)

    state_dict = _normalise_checkpoint_keys(
        torch.load(str(run_info["weight_file"]), map_location="cpu", weights_only=False)
    )
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        sys.exit(
            "[ERROR] Refusing to continue: the CodeT5 checkpoint did not load cleanly.\n"
            f"        missing keys   : {len(missing)} (e.g. {missing[:3]})\n"
            f"        unexpected keys: {len(unexpected)} (e.g. {unexpected[:3]})"
        )
    print(f"    Loaded {len(state_dict)} tensors into CodeT5Classifier (all keys matched).")
    return model, tokenizer


def load_backbone(run_info: dict):
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

    saved_dir = run_info["saved_dir"]
    print(f"[*] Loading fine-tuned {run_info['model_type']} classifier from: {saved_dir}")

    if run_info["model_type"] == "codet5":
        return _load_codet5_backbone(run_info)

    tokenizer = AutoTokenizer.from_pretrained(str(saved_dir), use_fast=True)
    config = AutoConfig.from_pretrained(str(saved_dir))
    model = AutoModelForSequenceClassification.from_config(config)

    state_dict = _normalise_checkpoint_keys(load_file(str(saved_dir / "model.safetensors")))
    missing, unexpected = model.load_state_dict(state_dict, strict=False)

    # Non-persistent buffers are rebuilt by the model itself and are safe to ignore.
    missing = [k for k in missing if not k.endswith(("position_ids", "token_type_ids"))]
    if missing or unexpected:
        sys.exit(
            "[ERROR] Refusing to continue: the fine-tuned checkpoint did not load cleanly, "
            "so the backbone would be partially randomly initialised.\n"
            f"        missing keys   : {len(missing)} (e.g. {missing[:3]})\n"
            f"        unexpected keys: {len(unexpected)} (e.g. {unexpected[:3]})"
        )
    print(f"    Loaded {len(state_dict)} tensors into {type(model).__name__} (all keys matched).")
    return model, tokenizer


def _forward_features(model: torch.nn.Module, batch: dict, model_type: str):
    """
    One batch through the backbone, returning (pooled embedding, raw logits).

    Logits are returned (not probabilities) so that the sliding-window path
    can average them over chunks, as utils.make_compute_metrics does.

    CodeT5Classifier returns only logits, so its encoder, masked mean pooling
    and head are called step by step to expose the pooled vector as well. In
    eval() mode this is identical to its forward().
    """
    if model_type == "codet5":
        encoded = model.encoder(
            input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
        )
        pooled = model._masked_mean_pool(encoded.last_hidden_state, batch["attention_mask"])
        logits = model.classifier(model.activation(model.pre_classifier(pooled)))
        embedding = pooled
    else:
        outputs = model(**batch, output_hidden_states=True)
        embedding = outputs.hidden_states[-1][:, 0, :]
        logits = outputs.logits

    return embedding.cpu().float().numpy(), logits.cpu().float().numpy()


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def extract_backbone_features(
    texts: list[str],
    model: torch.nn.Module,
    tokenizer: object,
    max_len: int,
    batch_size: int,
    model_type: str = "bert",
) -> tuple[np.ndarray, np.ndarray]:
    """Returns (pooled_embeddings [N, hidden], class_probabilities [N, num_labels])."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()

    all_emb: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []

    with torch.no_grad():
        for i in tqdm(range(0, len(texts), batch_size), desc="Extracting embeddings + logits"):
            batch = texts[i : i + batch_size]
            inputs = tokenizer(
                batch,
                return_tensors="pt",
                truncation=True,
                padding="max_length",
                max_length=max_len,
            ).to(device)

            emb, logits = _forward_features(model, dict(inputs), model_type)
            all_emb.append(emb)
            all_probs.append(_softmax(logits))

    return np.vstack(all_emb), np.vstack(all_probs)


def extract_backbone_features_sliding(
    texts: list[str],
    model: torch.nn.Module,
    tokenizer: object,
    max_len: int,
    stride: int,
    batch_size: int,
    desc: str = "",
    model_type: str = "bert",
) -> tuple[np.ndarray, np.ndarray]:
    """
    Sliding-window counterpart of extract_backbone_features: every document is
    split into overlapping chunks, each chunk is embedded and classified, and
    the per-chunk vectors are mean-pooled back to one vector per document.

    This is the aggregation the Trainer uses for its document-level metrics,
    so the resulting accuracy should match the one logged in MLflow.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()

    chunker = DocumentChunker(tokenizer, max_len=max_len, stride=stride, use_sliding_window=True)

    # Flatten all documents into chunks, remembering which document each came from.
    chunk_input_ids: list[list[int]] = []
    chunk_attention: list[list[int]] = []
    chunk_doc_ids: list[int] = []
    for doc_id, text in enumerate(tqdm(texts, desc=f"Chunking {desc}".strip())):
        enc = chunker.process([str(text)], return_tensors=False)
        for input_ids, attention_mask in zip(enc["input_ids"], enc["attention_mask"]):
            chunk_input_ids.append(input_ids)
            chunk_attention.append(attention_mask)
            chunk_doc_ids.append(doc_id)

    doc_ids_arr = np.asarray(chunk_doc_ids)
    print(f"    {len(texts)} documents -> {len(chunk_input_ids)} chunks "
          f"({len(chunk_input_ids) / max(len(texts), 1):.1f} per document)")

    chunk_emb: list[np.ndarray] = []
    chunk_logits: list[np.ndarray] = []

    with torch.no_grad():
        for i in tqdm(range(0, len(chunk_input_ids), batch_size), desc=f"Embedding {desc}".strip()):
            batch = tokenizer.pad(
                {
                    "input_ids": chunk_input_ids[i : i + batch_size],
                    "attention_mask": chunk_attention[i : i + batch_size],
                },
                padding="longest",
                pad_to_multiple_of=8,
                return_tensors="pt",
            ).to(device)

            emb, logits = _forward_features(model, dict(batch), model_type)
            chunk_emb.append(emb)
            chunk_logits.append(logits)

    chunk_emb_arr = np.vstack(chunk_emb)
    chunk_logits_arr = np.vstack(chunk_logits)

    # Mean-pool chunks back to documents in the original order. Logits are
    # averaged before the softmax, as in the Trainer's evaluation.
    doc_emb = np.zeros((len(texts), chunk_emb_arr.shape[1]), dtype=np.float32)
    doc_logits = np.zeros((len(texts), chunk_logits_arr.shape[1]), dtype=np.float32)
    for doc_id in range(len(texts)):
        idxs = np.where(doc_ids_arr == doc_id)[0]
        doc_emb[doc_id] = chunk_emb_arr[idxs].mean(axis=0)
        doc_logits[doc_id] = chunk_logits_arr[idxs].mean(axis=0)

    return doc_emb, _softmax(doc_logits)


# ─────────────────────────────────────────────────────────────────────────────
# Feature conditions
# ─────────────────────────────────────────────────────────────────────────────

def build_conditions(
    train_texts: pd.Series,
    val_texts: pd.Series,
    model: torch.nn.Module,
    tokenizer: object,
    max_len: int,
    stride: int,
    run_id: str,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, np.ndarray]]:
    train_list = train_texts.fillna("").tolist()
    val_list = val_texts.fillna("").tolist()

    print("[*] Computing TF-IDF features...")
    vectorizer = TfidfVectorizer(**TFIDF_CONFIG)
    X_train_tfidf = vectorizer.fit_transform(train_list).toarray()
    X_val_tfidf = vectorizer.transform(val_list).toarray()
    print(f"    TF-IDF dim: {X_train_tfidf.shape[1]}")

    # Extraction is the expensive step and depends only on the checkpoint and
    # the windowing, so it is cached per run id. "swlogit" = sliding window,
    # chunk logits mean-pooled; "truncated" = single pass.
    mode_suffix = "swlogit" if USE_SLIDING_WINDOW_FEATURES else "truncated"
    cache_dir = _RESULTS_DIR / "features"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{REPRESENTATION}__{BACKBONE}__{mode_suffix}__{run_id[:8]}.npz"

    cached = np.load(cache_path) if cache_path.exists() else None
    if cached is not None and (len(cached["probs_train"]), len(cached["probs_val"])) != (
            len(train_list), len(val_list)):
        # Same run, different split (e.g. the exclusion list changed).
        print(f"[!] Cache {cache_path.name} was built on a different split "
              f"({len(cached['probs_train'])}/{len(cached['probs_val'])}); re-extracting.")
        cached = None
    if cached is not None:
        print(f"[*] Reusing cached backbone features: {cache_path.name}")
        emb_train, probs_train = cached["emb_train"], cached["probs_train"]
        emb_val, probs_val = cached["emb_val"], cached["probs_val"]
    else:
        if USE_SLIDING_WINDOW_FEATURES:
            print("[*] Extracting backbone features with sliding window + doc-level mean pooling...")
            emb_train, probs_train = extract_backbone_features_sliding(
                train_list, model, tokenizer, max_len, stride, BATCH_SIZE,
                desc="(train)", model_type=BACKBONE,
            )
            emb_val, probs_val = extract_backbone_features_sliding(
                val_list, model, tokenizer, max_len, stride, BATCH_SIZE,
                desc="(val)", model_type=BACKBONE,
            )
        else:
            print("[*] Extracting backbone features from a single truncated pass...")
            emb_train, probs_train = extract_backbone_features(
                train_list, model, tokenizer, max_len, BATCH_SIZE, model_type=BACKBONE)
            emb_val, probs_val = extract_backbone_features(
                val_list, model, tokenizer, max_len, BATCH_SIZE, model_type=BACKBONE)
        np.savez_compressed(
            cache_path,
            emb_train=emb_train, probs_train=probs_train,
            emb_val=emb_val, probs_val=probs_val,
        )
        print(f"[*] Cached backbone features to: {cache_path.name}")
    print(f"    Embedding dim: {emb_train.shape[1]}  |  Probability dim: {probs_train.shape[1]}\n")

    def scaled(train_raw: np.ndarray, val_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        scaler = StandardScaler()
        return scaler.fit_transform(train_raw), scaler.transform(val_raw)

    conditions = {
        "tfidf_only": scaled(X_train_tfidf, X_val_tfidf),
        "embedding_only": scaled(emb_train, emb_val),
        "concat_fusion": scaled(
            np.hstack([X_train_tfidf, emb_train]), np.hstack([X_val_tfidf, emb_val])
        ),
        "logit_stack_fusion": scaled(
            np.hstack([X_train_tfidf, probs_train]), np.hstack([X_val_tfidf, probs_val])
        ),
    }
    blocks = {
        "tfidf_train": X_train_tfidf,
        "tfidf_val": X_val_tfidf,
        "probs_train": probs_train,
        "probs_val": probs_val,
    }
    return conditions, blocks


# ─────────────────────────────────────────────────────────────────────────────
# Classifiers (matched to training/models/ml.py for comparability)
# ─────────────────────────────────────────────────────────────────────────────

def get_classifiers() -> dict:
    return {
        "KNN":                 KNeighborsClassifier(n_neighbors=5),
        "Random_Forest":       RandomForestClassifier(n_estimators=400, random_state=42),
        "SVM_Linear":          LinearSVC(max_iter=2000, random_state=42),
        "XGBoost":             XGBClassifier(
                                   n_estimators=400, max_depth=9,
                                   eval_metric="mlogloss", random_state=42,
                               ),
        "Logistic_Regression": LogisticRegression(max_iter=2000, random_state=42),
    }


def train_and_evaluate(
    X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray,
) -> dict[str, dict]:
    results: dict[str, dict] = {}
    for name, clf in get_classifiers().items():
        try:
            t0 = time.time()
            clf.fit(X_train, y_train)
            elapsed = time.time() - t0
            y_pred = clf.predict(X_val)
            results[name] = {
                "train_time_sec": elapsed,
                "accuracy":  accuracy_score(y_val, y_pred),
                "precision": precision_score(y_val, y_pred, average="weighted", zero_division=0),
                "recall":    recall_score(y_val, y_pred, average="weighted"),
                "f1_score":  f1_score(y_val, y_pred, average="weighted"),
            }
        except Exception as exc:
            print(f"  [ERROR] {name}: {exc}")
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Reporting
# ─────────────────────────────────────────────────────────────────────────────

def _mcnemar(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    """
    Exact McNemar test on the paired predictions of two classifiers.

    Only the rows where they disagree carry information: `b` counts rows where
    A is right and B wrong, `c` the reverse. Under the null that neither is
    better, each disagreement is a coin flip, so the p-value is a two-sided
    binomial test on b out of b+c. The exact form is used rather than the
    chi-square approximation because b+c is small here.
    """
    from scipy.stats import binomtest

    a_correct = pred_a == y_true
    b_correct = pred_b == y_true
    b = int(np.sum(a_correct & ~b_correct))
    c = int(np.sum(~a_correct & b_correct))

    if b + c == 0:
        return {"b": b, "c": c, "p_value": 1.0}
    return {
        "b": b,
        "c": c,
        "p_value": float(binomtest(b, b + c, 0.5).pvalue),
    }


def evaluate_soft_vote(
    blocks: dict[str, np.ndarray],
    y_train: np.ndarray,
    y_val: np.ndarray,
    groups_val: np.ndarray,
) -> dict:
    """
    Late fusion: keep both models in their own feature space and combine only
    their decisions, as  w * P_tfidf + (1 - w) * P_backbone.

    Unlike feature-level fusion, this leaves the TF-IDF features undiluted.

    w cannot be tuned on the training set, where the fine-tuned encoder's
    probabilities are overconfident, nor on the rows it is scored on. The
    validation set is therefore split in half by prompt: w is selected on the
    blend half and all accuracies are reported on the other (report) half.
    """
    from sklearn.model_selection import GroupShuffleSplit

    X_train, X_val = blocks["tfidf_train"], blocks["tfidf_val"]
    P_backbone_val = blocks["probs_val"]

    clf = XGBClassifier(
        n_estimators=400, max_depth=9, eval_metric="mlogloss", random_state=42,
    )
    print("[*] Soft voting: fitting XGBoost on TF-IDF and blending with backbone probabilities...")
    clf.fit(X_train, y_train)
    P_tfidf_val = clf.predict_proba(X_val)

    weights = np.linspace(0.0, 1.0, 21)

    def blended(idx: np.ndarray, w: float) -> np.ndarray:
        return (w * P_tfidf_val[idx] + (1 - w) * P_backbone_val[idx]).argmax(axis=1)

    # One report half has ~500 samples, so the gain is also averaged over
    # N_SOFT_VOTE_REPEATS random blend/report splits.
    repeats = []
    for seed in range(N_SOFT_VOTE_REPEATS):
        b_idx, r_idx = next(
            GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed).split(
                X_val, y_val, groups=groups_val
            )
        )
        w_seed = float(weights[int(np.argmax(
            [accuracy_score(y_val[b_idx], blended(b_idx, w)) for w in weights]
        ))])
        fusion_acc = float(accuracy_score(y_val[r_idx], blended(r_idx, w_seed)))
        tfidf_acc = float(accuracy_score(y_val[r_idx], P_tfidf_val[r_idx].argmax(axis=1)))
        enc_acc = float(accuracy_score(y_val[r_idx], P_backbone_val[r_idx].argmax(axis=1)))
        # Gain is measured against the stronger component on the same rows.
        repeats.append({"seed": seed, "weight": w_seed,
                        "fusion": fusion_acc, "tfidf": tfidf_acc, "encoder": enc_acc,
                        "delta": fusion_acc - tfidf_acc,
                        "delta_vs_best": fusion_acc - max(tfidf_acc, enc_acc)})

    deltas = np.array([r["delta"] for r in repeats])
    deltas_best = np.array([r["delta_vs_best"] for r in repeats])
    repeat_summary = {
        "n_repeats": len(repeats),
        "mean_delta": float(deltas.mean()),
        "std_delta": float(deltas.std(ddof=1)),
        "win_rate": float((deltas > 0).mean()),
        "mean_delta_vs_best": float(deltas_best.mean()),
        "std_delta_vs_best": float(deltas_best.std(ddof=1)),
        "win_rate_vs_best": float((deltas_best > 0).mean()),
        "median_weight": float(np.median([r["weight"] for r in repeats])),
        "per_seed": repeats,
    }
    print(f"    Across {len(repeats)} random blend/report splits: "
          f"mean delta vs TF-IDF {deltas.mean():+.4f} (sd {deltas.std(ddof=1):.4f}, "
          f"wins {(deltas > 0).mean():.0%}); "
          f"vs stronger component {deltas_best.mean():+.4f} "
          f"(sd {deltas_best.std(ddof=1):.4f}, wins {(deltas_best > 0).mean():.0%})")

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=42)
    blend_idx, report_idx = next(splitter.split(X_val, y_val, groups=groups_val))

    blend_scores = [accuracy_score(y_val[blend_idx], blended(blend_idx, w)) for w in weights]
    best_w = float(weights[int(np.argmax(blend_scores))])
    print(f"    Weight selected on the blend half ({len(blend_idx)} samples): w={best_w:.2f} "
          f"(w=1 is TF-IDF only, w=0 is backbone only)")

    report_pred = blended(report_idx, best_w)
    y_report = y_val[report_idx]

    # Baselines on the very same rows the fusion score is computed on.
    tfidf_pred = P_tfidf_val[report_idx].argmax(axis=1)
    backbone_pred = P_backbone_val[report_idx].argmax(axis=1)
    tfidf_report = float(accuracy_score(y_report, tfidf_pred))
    backbone_report = float(accuracy_score(y_report, backbone_pred))

    # Paired McNemar test against the stronger component.
    stronger_pred = tfidf_pred if tfidf_report >= backbone_report else backbone_pred
    stronger_name = "TF-IDF" if tfidf_report >= backbone_report else "encoder"
    mcnemar = _mcnemar(y_report, report_pred, stronger_pred)

    full_scores = [accuracy_score(y_val, blended(np.arange(len(y_val)), w)) for w in weights]

    result = {
        "weight": best_w,
        "report_samples": int(len(report_idx)),
        "accuracy": float(accuracy_score(y_report, report_pred)),
        "precision": float(precision_score(y_report, report_pred, average="weighted", zero_division=0)),
        "recall": float(recall_score(y_report, report_pred, average="weighted")),
        "f1_score": float(f1_score(y_report, report_pred, average="weighted")),
        "tfidf_only_accuracy": tfidf_report,
        "backbone_only_accuracy": backbone_report,
        "mcnemar_vs_stronger": {**mcnemar, "stronger_component": stronger_name},
        # Upper bound: w tuned on the full validation set (not a fair estimate).
        "oracle_weight": float(weights[int(np.argmax(full_scores))]),
        "oracle_accuracy": float(max(full_scores)),
        "val_curve": {f"{w:.2f}": float(s) for w, s in zip(weights, full_scores)},
        "repeated_splits": repeat_summary,
    }

    print(f"\n  --- soft_vote_fusion (late fusion, scored on {len(report_idx)} held-out samples) ---")
    print(f"  XGBoost on TF-IDF alone          : {tfidf_report:.4f}")
    print(f"  Backbone alone                   : {backbone_report:.4f}")
    print(f"  Soft vote @ w={best_w:.2f}              : {result['accuracy']:.4f}  "
          f"f1={result['f1_score']:.4f}   delta vs TF-IDF {result['accuracy'] - tfidf_report:+.4f}")
    print(f"  [oracle, full val] w={result['oracle_weight']:.2f} -> {result['oracle_accuracy']:.4f}")
    print(f"  [repeated splits]  vs TF-IDF {repeat_summary['mean_delta']:+.4f} "
          f"(wins {repeat_summary['win_rate']:.0%})  |  "
          f"vs stronger {repeat_summary['mean_delta_vs_best']:+.4f} "
          f"(sd {repeat_summary['std_delta_vs_best']:.4f}, "
          f"wins {repeat_summary['win_rate_vs_best']:.0%})")
    print(f"  [McNemar vs {stronger_name}] b={mcnemar['b']} c={mcnemar['c']} "
          f"p={mcnemar['p_value']:.4f}"
          f"{'  (significant at 0.05)' if mcnemar['p_value'] < 0.05 else '  (not significant)'}")
    return result


def print_condition_table(condition: str, results: dict[str, dict]) -> None:
    print(f"\n  --- {condition} ---")
    header = f"  {'Classifier':<22} {'Accuracy':>9} {'Precision':>9} {'Recall':>9} {'F1':>9} {'Time(s)':>9}"
    print(header)
    for name, m in results.items():
        print(
            f"  {name:<22} {m['accuracy']:9.4f} {m['precision']:9.4f} "
            f"{m['recall']:9.4f} {m['f1_score']:9.4f} {m['train_time_sec']:9.1f}"
        )


def print_final_comparison(
    all_results: dict[str, dict[str, dict]],
    backbone_reference: float,
    backbone_own: float,
    tfidf_reference: dict,
) -> None:
    best_per_condition = {
        cond: max(res.items(), key=lambda kv: kv[1]["accuracy"])
        for cond, res in all_results.items()
    }
    print(f"\n{'=' * 78}")
    print("  Best classifier per condition")
    print(f"{'-' * 78}")
    for cond, (clf_name, m) in best_per_condition.items():
        print(f"  {cond:<22} {clf_name:<20} acc={m['accuracy']:.4f}  f1={m['f1_score']:.4f}")
    print(f"{'-' * 78}")
    feature_mode = "sliding-window pooled" if USE_SLIDING_WINDOW_FEATURES else "single truncated pass"
    print(f"  Reference: backbone alone on the extracted features ({feature_mode}) = {backbone_own:.4f}")
    print(f"  Reference: backbone alone as the Trainer reported it = {backbone_reference:.4f}")
    if tfidf_reference:
        print(
            f"  Reference: best existing TF-IDF-only classical run "
            f"({tfidf_reference['run_name']}) = {tfidf_reference['accuracy']:.4f}"
        )
    best_fusion = max(
        best_per_condition[cond][1]["accuracy"]
        for cond in ("concat_fusion", "logit_stack_fusion", "soft_vote_fusion")
        if cond in best_per_condition
    )
    best_ingredient = max(
        [backbone_own]
        + [
            best_per_condition[cond][1]["accuracy"]
            for cond in ("tfidf_only", "embedding_only")
            if cond in best_per_condition
        ]
    )
    best_known = max(best_ingredient, backbone_reference, tfidf_reference.get("accuracy", 0.0))

    def verdict_for(delta: float) -> str:
        return "GAIN" if delta > 0.005 else ("ROUGHLY EQUAL" if abs(delta) <= 0.005 else "NO GAIN")

    print(f"{'-' * 78}")
    print(f"  Best fusion accuracy             : {best_fusion:.4f}")
    print(f"  Best single ingredient alone     : {best_ingredient:.4f}"
          f"   delta {best_fusion - best_ingredient:+.4f}"
          f"  -> {verdict_for(best_fusion - best_ingredient)}")
    print(f"  Best reference result            : {best_known:.4f}"
          f"   delta {best_fusion - best_known:+.4f}"
          f"  -> {verdict_for(best_fusion - best_known)}")
    print(f"{'=' * 78}\n")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def configure(backbone: str, representation: str) -> None:
    """Select the backbone and representation (overrides the defaults above)."""
    global BACKBONE, REPRESENTATION, _REPR
    global INPUT_COLUMN, USE_SLIDING_WINDOW_FEATURES

    BACKBONE = backbone
    REPRESENTATION = representation
    _REPR = REPRESENTATIONS[REPRESENTATION]
    INPUT_COLUMN = REPRESENTATION_COLUMNS[REPRESENTATION]
    USE_SLIDING_WINDOW_FEATURES = _REPR["sliding_window"]


def _apply_cli_overrides() -> None:
    global RUN_FEATURE_CONDITIONS

    parser = argparse.ArgumentParser(description="Hybrid feature/decision fusion evaluation")
    parser.add_argument("--backbone", default=BACKBONE, choices=["bert", "codebert", "codet5"])
    parser.add_argument("--representation", default=REPRESENTATION, choices=list(REPRESENTATIONS))
    parser.add_argument(
        "--skip-feature-conditions", action="store_true",
        help="Only run the soft-vote fusion (fast when features are cached).",
    )
    args = parser.parse_args()

    configure(args.backbone, args.representation)
    if args.skip_feature_conditions:
        RUN_FEATURE_CONDITIONS = False


def main() -> None:
    _apply_cli_overrides()
    print(f"\n{'=' * 78}")
    print(f"  Hybrid Fusion  |  backbone={BACKBONE!r}  representation={REPRESENTATION!r}")
    print(f"  {_REPR['label']}  ({DATASET_PATH.name}, column={INPUT_COLUMN}, "
          f"sliding_window={_REPR['sliding_window']})")
    print(f"{'=' * 78}\n")

    run_info = resolve_run(BACKBONE)
    tfidf_reference = fetch_tfidf_only_reference()

    df_raw = load_dataset()
    split = prepare_and_split(
        df_raw, target_models=TARGET_MODELS, min_tokens=MIN_TOKEN_COUNT, input_column=INPUT_COLUMN,
    )
    print(f"[*] Train: {len(split.train_df)}  Val: {len(split.val_df)}\n")

    model, tokenizer = load_backbone(run_info)
    conditions, blocks = build_conditions(
        split.train_df[INPUT_COLUMN], split.val_df[INPUT_COLUMN],
        model, tokenizer, run_info["max_len"], run_info["stride"], run_info["run_id"],
    )
    probs_val = blocks["probs_val"]
    y_train = split.train_df["model_class"].to_numpy()
    y_val = split.val_df["model_class"].to_numpy()
    groups_val = split.val_df["prompt"].to_numpy()

    # Sanity checks on the extracted features: the backbone alone must be well
    # above chance (otherwise the checkpoint did not load), and with the sliding
    # window it should reproduce the accuracy the Trainer reported.
    mode = "sliding-window pooled" if USE_SLIDING_WINDOW_FEATURES else "single truncated pass"
    backbone_own = float(accuracy_score(y_val, probs_val.argmax(axis=1)))
    trainer_reported = run_info["reference_accuracy"]
    print(f"[*] Backbone accuracy from extracted features ({mode}): {backbone_own:.4f}")
    print(f"    Trainer reported for this run: {trainer_reported:.4f}  "
          f"(delta {backbone_own - trainer_reported:+.4f})")
    if backbone_own < 0.30:
        sys.exit(
            f"[ERROR] Backbone accuracy {backbone_own:.4f} is at chance level - "
            f"the checkpoint almost certainly did not load correctly. Aborting."
        )
    if USE_SLIDING_WINDOW_FEATURES and abs(backbone_own - trainer_reported) > 0.03:
        print(
            f"[WARNING] Extracted-feature accuracy differs from the Trainer's own metric by "
            f"{abs(backbone_own - trainer_reported):.4f}. The chunking/pooling here may not "
            f"match what training did - treat the fusion numbers with caution."
        )

    all_results: dict[str, dict[str, dict]] = {}
    mlflow.set_tracking_uri(_MLRUNS_DIR.as_uri())
    mlflow.set_experiment(EXPERIMENT_NAME)
    with mlflow.start_run(run_name=f"hybrid_fusion_{BACKBONE}"):
        mlflow.set_tags({
            "backbone": BACKBONE,
            "backbone_run_id": run_info["run_id"],
            "representation": REPRESENTATION,
            "dataset_filename": DATASET_PATH.name,
            "dataset_input_feature": INPUT_COLUMN,
        })
        mlflow.log_params({f"tfidf_{k}": v for k, v in TFIDF_CONFIG.items()})
        mlflow.log_param("max_len", run_info["max_len"])
        mlflow.log_metrics({
            "backbone_own_accuracy": backbone_own,
            "backbone_trainer_reported_accuracy": run_info["reference_accuracy"],
        })
        mlflow.log_param("feature_extraction", "sliding_window_pooled"
                         if USE_SLIDING_WINDOW_FEATURES else "single_truncated_pass")

        for condition, (X_train, X_val) in (conditions.items() if RUN_FEATURE_CONDITIONS else []):
            print(f"\n[*] Training classifiers on condition: {condition} (dim={X_train.shape[1]})")
            results = train_and_evaluate(X_train, y_train, X_val, y_val)
            all_results[condition] = results
            print_condition_table(condition, results)
            for clf_name, m in results.items():
                mlflow.log_metrics({
                    f"{condition}__{clf_name}__accuracy": m["accuracy"],
                    f"{condition}__{clf_name}__f1": m["f1_score"],
                    f"{condition}__{clf_name}__precision": m["precision"],
                    f"{condition}__{clf_name}__recall": m["recall"],
                })

        soft_vote = evaluate_soft_vote(blocks, y_train, y_val, groups_val)
        all_results["soft_vote_fusion"] = {"SoftVote_XGBoost": soft_vote}
        mlflow.log_metrics({
            "soft_vote__accuracy": soft_vote["accuracy"],
            "soft_vote__f1": soft_vote["f1_score"],
            "soft_vote__tfidf_only_same_rows": soft_vote["tfidf_only_accuracy"],
            "soft_vote__oracle_accuracy": soft_vote["oracle_accuracy"],
        })
        mlflow.log_param("soft_vote_weight", soft_vote["weight"])

        results_dir = _RESULTS_DIR / REPRESENTATION
        results_dir.mkdir(parents=True, exist_ok=True)
        results_path = results_dir / f"hybrid_fusion_{BACKBONE}.json"
        with open(results_path, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2)
        mlflow.log_artifact(str(results_path))

    print_final_comparison(
        all_results, run_info["reference_accuracy"], backbone_own, tfidf_reference,
    )


if __name__ == "__main__":
    main()
