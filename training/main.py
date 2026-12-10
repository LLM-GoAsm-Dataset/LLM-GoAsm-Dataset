"""
Go-Stylometry training entry point
==================================
Trains the classifiers used for LLM authorship attribution on one
representation (Go source code or one of the three assembly variants):
fine-tuned encoders (BERT, CodeBERT, CodeT5+, Longformer, ModernBERT,
Qwen3-4B) and TF-IDF classifiers (KNN, RF, SVM, XGBoost, LR).

The dataset (datasets/llm-goasm-dataset.jsonl) has one row per program
and one column per representation (utils.REPRESENTATIONS):
  source_code            go-code-data
  source_linked_asm      asm-base-data
  simplified_asm         asm-clean-data
  nonopt_simplified_asm  asm-noopt-data

All models share one prompt-grouped train/validation split
(utils.prepare_and_split). Every model gets its own MLflow run with:
  - the dataset, split sizes and hyperparameters as params, logged before
    training starts
  - a run_config.json artifact with the same information
  - the train/validation splits as MLflow dataset inputs
  - per-epoch metrics and the final validation metrics (best_*)
Checkpoints are written to training/saved_models/<representation>/<model>/.

Usage (the paper uses the sliding window for assembly, not for source code):
    cd training
    python main.py --representation simplified_asm --sliding-window --models bert codebert xgb
    python main.py --representation source_code --models codet5 xgb
"""

import os
import sys
import json
import time
import hashlib
import argparse
import tempfile
import textwrap
from pathlib import Path

import torch
import mlflow

from models import (
    bert,
    codebert,
    longformer,
    codet5,
    modernbert,
    qwen3_4b,
    ml,
)
from utils import DATASET_PATH, REPRESENTATIONS, DataSplit, load_dataset, prepare_and_split

# ---------------------------------------------------------------------------
# Paths (all relative to this file so the script is location-independent)
# ---------------------------------------------------------------------------
TRAINING_DIR = Path(__file__).resolve().parent
SAVED_MODELS_DIR = TRAINING_DIR / "saved_models"
RESULTS_DIR = TRAINING_DIR / "results"
MLRUNS_DIR = TRAINING_DIR / "mlruns"

# ---------------------------------------------------------------------------
# Experiment config
# ---------------------------------------------------------------------------
EXPERIMENT_NAME = "go_stylometry"

TARGET_MODELS = [
    "openai_gpt-5-mini",
    "google_gemini-2__5-flash",
    "qwen_qwen3-coder",
    "meta-llama_llama-4-scout",
    "x-ai_grok-code-fast-1",
]

# Programs whose simplified assembly is empty or has fewer bert-base-cased
# tokens than this are excluded from every representation
# (utils.common_exclusion_keys), so all representations share one split.
MIN_TOKEN_COUNT = 100

# Map CLI name → module; edit here to add/remove models
_MODELS = {
    "bert": bert,
    "codebert": codebert,
    "longformer": longformer,
    "codet5": codet5,
    "modernbert": modernbert,
    "qwen3_4b": qwen3_4b,
    **{key: ml.make_module(clf) for clf, key in ml._MODULE_KEYS.items()},
}


# ---------------------------------------------------------------------------
# Terminal helpers
# ---------------------------------------------------------------------------

def _banner(text: str) -> None:
    width = 72
    border = "=" * width
    print(f"\n{border}")
    for line in textwrap.wrap(text, width - 4):
        print(f"  {line}")
    print(f"{border}\n")


def _print_metrics(metrics: dict) -> None:
    for k, v in sorted(metrics.items()):
        if isinstance(v, float):
            print(f"  {k:<40} {v:.4f}")
        else:
            print(f"  {k:<40} {v}")


def _summary_table(all_results: list[dict]) -> None:
    metric_keys = ["eval_accuracy", "eval_f1", "eval_precision", "eval_recall"]
    col_w = 14
    header = f"{'Model':<14}" + "".join(
        f"{k.replace('eval_', ''):<{col_w}}" for k in metric_keys
    )
    sep = "=" * len(header)
    print(f"\n{sep}\n{header}\n{'-' * len(header)}")
    for r in all_results:
        m = r.get("final_metrics", {})
        row = f"{r['model_type']:<14}"
        for k in metric_keys:
            val = m.get(k, float("nan"))
            row += f"{val:<{col_w}.4f}"
        print(row)
    print(sep)


# ---------------------------------------------------------------------------
# Hardware / precision setup
# ---------------------------------------------------------------------------

def setup_hardware() -> None:
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        count = torch.cuda.device_count()
        print(f"[*] GPU available: {name}  (devices: {count})")
        os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    else:
        print("[*] CUDA is NOT available – running on CPU.")


# ---------------------------------------------------------------------------
# MLflow helpers
# ---------------------------------------------------------------------------

def setup_mlflow(tracking_uri: str | None = None) -> None:
    # Priority: CLI --mlflow-uri > MLFLOW_TRACKING_URI env var > local mlruns dir
    uri = tracking_uri or os.environ.get("MLFLOW_TRACKING_URI") or MLRUNS_DIR.as_uri()
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(EXPERIMENT_NAME)
    print(f"[*] MLflow tracking URI : {uri}")
    print(f"[*] MLflow experiment   : {EXPERIMENT_NAME}")


def _dataset_md5(path: Path, num_bytes: int = 10 * 1024 * 1024) -> str:
    """MD5 of the first 10 MB – fast integrity check without hashing the full file."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        h.update(f.read(num_bytes))
    return h.hexdigest()


def log_dataset_inputs(split: DataSplit, path: Path) -> None:
    """Register train and val splits as formal MLflow DatasetInputs."""
    for df_part, context in ((split.train_df, "training"), (split.val_df, "validation")):
        dataset = mlflow.data.from_pandas(
            df_part,
            source=str(path),
            name=f"{path.stem}_{context}",
            targets="model",
        )
        mlflow.log_input(dataset, context=context)


def log_run_config_artifact(
    model_module,
    epochs: int,
    use_sliding_window: bool,
    dataset_path: Path,
    dataset_md5: str,
    split: DataSplit,
) -> None:
    """
    Write run_config.json and log it as an MLflow artifact BEFORE training starts.
    This is the single source of truth for reproducing the run.
    """
    config = {
        "model_type": model_module.MODEL_TYPE,
        "model_id": model_module.MODEL_ID,
        "epochs": epochs,
        "use_sliding_window": use_sliding_window,
        "target_models": TARGET_MODELS,
        "dataset": {
            "path": str(dataset_path),
            "md5_first_10mb": dataset_md5,
        },
        "split": {
            "train_samples": len(split.train_df),
            "val_samples": len(split.val_df),
            "num_labels": split.num_labels,
            "classes": split.id2label,
        },
        "hyperparameters": model_module.DEFAULT_CONFIG,
    }
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False, prefix="run_config_"
    ) as tmp:
        json.dump(config, tmp, indent=2)
        tmp_path = tmp.name
    mlflow.log_artifact(tmp_path, artifact_path="config")
    os.unlink(tmp_path)


# ---------------------------------------------------------------------------
# Per-model training
# ---------------------------------------------------------------------------

def train_model(
    model_type: str,
    split: DataSplit,
    use_sliding_window: bool,
    epochs: int,
    dataset_md5: str,
    representation: str,
    dataset_path: Path,
) -> dict:
    """
    Open an MLflow run, log all reproducibility data, train the model,
    then log the final metrics and return the result dict.
    """
    model_module = _MODELS[model_type]
    input_column = REPRESENTATIONS[representation]
    save_dir = str(SAVED_MODELS_DIR / representation / model_type)
    results_dir = str(RESULTS_DIR / representation / model_type)

    _banner(f"Training: {model_type.upper()}  |  model_id={model_module.MODEL_ID}")

    with mlflow.start_run(run_name=model_type):

        # ---- log everything BEFORE training so it survives a crash ----
        mlflow.set_tags(
            {
                "model_type": model_type,
                "model_id": model_module.MODEL_ID,
                "use_sliding_window": str(use_sliding_window),
                # Representation of this run; also the checkpoint folder name.
                "representation": representation,
            }
        )

        # Dataset + split params (shared across all models in this session)
        mlflow.log_params(
            {
                "dataset_path": str(dataset_path),
                "dataset_filename": dataset_path.name,
                "dataset_md5_first_10mb": dataset_md5,
                "dataset_target_models": ",".join(TARGET_MODELS),
                "dataset_num_target_models": len(TARGET_MODELS),
                "dataset_input_feature": input_column,
                "representation": representation,
                "split_train_samples": len(split.train_df),
                "split_val_samples": len(split.val_df),
                "split_num_labels": split.num_labels,
            }
        )

        # Hyperparameters from DEFAULT_CONFIG (logged before training starts)
        mlflow.log_params(
            {
                **{f"hp_{k}": v for k, v in model_module.DEFAULT_CONFIG.items()},
                "hp_epochs": epochs,
                "hp_use_sliding_window": use_sliding_window,
            }
        )

        # Dataset splits linked as formal MLflow DatasetInputs (before training)
        log_dataset_inputs(split, dataset_path)

        # Reproducibility artifact (written before training)
        log_run_config_artifact(
            model_module, epochs, use_sliding_window, dataset_path, dataset_md5, split
        )

        # ---- train ----
        t0 = time.time()
        result = model_module.train_stylometry_model(
            split=split,
            use_sliding_window=use_sliding_window,
            epochs=epochs,
            save_dir=save_dir,
            results_dir=results_dir,
            input_column=input_column,
        )
        elapsed = time.time() - t0

        # ---- log post-training info ----
        mlflow.log_params({"saved_model_path": result["save_dir"]})
        mlflow.log_metric("training_time_seconds", elapsed)

        # Final best-model metrics (prefixed best_ so they're distinct from per-epoch eval_)
        best_metrics: dict[str, float] = {
            k.replace("eval_", "best_"): float(v)
            for k, v in result["final_metrics"].items()
            if isinstance(v, (int, float))
        }
        mlflow.log_metrics(best_metrics)

    # ---- terminal output ----
    print(f"\n[{model_type}] Completed in {elapsed:.0f}s")
    print(f"[{model_type}] Final validation metrics:")
    _print_metrics(result["final_metrics"])
    print(f"[{model_type}] Saved to: {result['save_dir']}")

    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    all_model_names = list(_MODELS.keys())
    parser = argparse.ArgumentParser(description="Go-Stylometry model trainer")
    parser.add_argument(
        "--models",
        nargs="+",
        default=all_model_names,
        choices=all_model_names,
        metavar="MODEL",
        help=f"Models to train (default: all). Choices: {all_model_names}",
    )
    parser.add_argument(
        "--epochs", type=int, default=10,
        help="Number of training epochs (default: 10)",
    )
    parser.add_argument(
        "--representation", choices=list(REPRESENTATIONS), default="simplified_asm",
        help="Representation to train on (default: simplified_asm)",
    )
    parser.add_argument(
        "--sliding-window", action="store_true", default=False,
        help="Enable sliding-window chunking (default: truncate to max_len)",
    )
    parser.add_argument(
        "--dataset", type=str, default=str(DATASET_PATH),
        help="Path to the JSONL dataset (default: datasets/llm-goasm-dataset.jsonl)",
    )
    parser.add_argument(
        "--mlflow-uri", type=str, default=None,
        help=(
            "MLflow tracking URI (e.g. http://localhost:5000). "
            "Falls back to MLFLOW_TRACKING_URI env var, then local mlruns dir."
        ),
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    use_sliding_window = args.sliding_window
    input_column = REPRESENTATIONS[args.representation]
    dataset_path = Path(args.dataset)

    _banner(
        f"Go-Stylometry  |  models={args.models}  "
        f"epochs={args.epochs}  sliding_window={use_sliding_window}  "
        f"representation={args.representation} (column {input_column})"
    )

    setup_hardware()

    _banner(f"Loading dataset: {dataset_path}")
    df = load_dataset(dataset_path)
    print(f"  Rows   : {len(df)}")

    setup_mlflow(args.mlflow_uri)

    dataset_md5 = _dataset_md5(dataset_path)

    # Split once here so every model trains and evaluates on identical rows.
    _banner("Preparing shared train/val split")
    split = prepare_and_split(df, target_models=TARGET_MODELS, input_column=input_column, min_tokens=MIN_TOKEN_COUNT)

    all_results: list[dict] = []
    for model_type in args.models:
        try:
            result = train_model(
                model_type=model_type,
                split=split,
                use_sliding_window=use_sliding_window,
                epochs=args.epochs,
                dataset_md5=dataset_md5,
                representation=args.representation,
                dataset_path=dataset_path,
            )
            all_results.append(result)
        except Exception as exc:
            print(f"\n[ERROR] {model_type} failed: {exc}", file=sys.stderr)
            import traceback
            traceback.print_exc()
            all_results.append({"model_type": model_type, "final_metrics": {}, "error": str(exc)})

    _banner("Training Summary")
    _summary_table(all_results)

    print(f"MLflow UI  :  mlflow ui --backend-store-uri {MLRUNS_DIR}")
    print(f"Saved models: {SAVED_MODELS_DIR}\n")


if __name__ == "__main__":
    main()
