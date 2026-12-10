"""Traditional ML classifiers (KNN, RF, SVM, XGBoost, LR) with TF-IDF features.

Each classifier is exposed as an independent module via make_module(), so it
gets its own MLflow run and can be selected individually on the CLI.
"""

import json
import os
import time
import types
import warnings
from operator import methodcaller

import joblib
import mlflow
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

from utils import DataSplit

_TFIDF_CONFIG = {
    "tfidf_max_features": 1000,
    "tfidf_ngram_range": [1, 1],
    "tfidf_use_idf": False,
    "tfidf_token_pattern": r"(?u)\b\w+\b",
}

_CLF_CONFIG = {
    "KNN":                 {"knn_n_neighbors": 5},
    "Random_Forest":       {"rf_n_estimators": 400},
    "SVM_Linear":          {"svm_max_iter": 2000},
    "XGBoost":             {"xgb_n_estimators": 400, "xgb_max_depth": 9},
    "Logistic_Regression": {"lr_max_iter": 2000},
}

_CLF_IDS = {
    "KNN":                 "tfidf-knn",
    "Random_Forest":       "tfidf-rf",
    "SVM_Linear":          "tfidf-svm",
    "XGBoost":             "tfidf-xgb",
    "Logistic_Regression": "tfidf-lr",
}

# Canonical CLI key for each classifier – used as MODEL_TYPE and _MODELS key.
_MODULE_KEYS = {
    "KNN":                 "knn",
    "Random_Forest":       "rf",
    "SVM_Linear":          "svm",
    "XGBoost":             "xgb",
    "Logistic_Regression": "lr",
}


def _build_classifier(clf_name: str):
    cfg = _CLF_CONFIG[clf_name]
    if clf_name == "KNN":
        return KNeighborsClassifier(n_neighbors=cfg["knn_n_neighbors"])
    if clf_name == "Random_Forest":
        return RandomForestClassifier(n_estimators=cfg["rf_n_estimators"], random_state=42)
    if clf_name == "SVM_Linear":
        return LinearSVC(max_iter=cfg["svm_max_iter"], random_state=42)
    if clf_name == "XGBoost":
        return XGBClassifier(
            n_estimators=cfg["xgb_n_estimators"],
            max_depth=cfg["xgb_max_depth"],
            eval_metric="mlogloss",
            random_state=42,
        )
    if clf_name == "Logistic_Regression":
        return LogisticRegression(max_iter=cfg["lr_max_iter"], random_state=42)
    raise ValueError(f"Unknown classifier: {clf_name}")


def _train_single(
    clf_name: str,
    split: DataSplit,
    save_dir: str,
    results_dir: str,
    input_column: str,
) -> dict:
    model_type = _MODULE_KEYS[clf_name]
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    X_train_raw = split.train_df[input_column].fillna("").tolist()
    X_val_raw = split.val_df[input_column].fillna("").tolist()
    y_train = split.train_df["model_class"].to_numpy()
    y_val = split.val_df["model_class"].to_numpy()

    print(f"[{model_type}] Fitting TF-IDF (max_features={_TFIDF_CONFIG['tfidf_max_features']})...")
    vectorizer = TfidfVectorizer(
        use_idf=_TFIDF_CONFIG["tfidf_use_idf"],
        max_features=_TFIDF_CONFIG["tfidf_max_features"],
        ngram_range=tuple(_TFIDF_CONFIG["tfidf_ngram_range"]),
        token_pattern=_TFIDF_CONFIG["tfidf_token_pattern"],
    )
    X_train = vectorizer.fit_transform(X_train_raw).toarray()
    X_val = vectorizer.transform(X_val_raw).toarray()

    clf = _build_classifier(clf_name)
    print(f"[{model_type}] Training {clf_name}...", end=" ", flush=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t0 = time.time()
        clf.fit(X_train, y_train)
        train_time = time.time() - t0

    y_pred = clf.predict(X_val)
    acc = float(accuracy_score(y_val, y_pred))
    p, r, f1, _ = precision_recall_fscore_support(y_val, y_pred, average="weighted", zero_division=0)
    print(f"Acc={acc:.4f}  F1={f1:.4f}  ({train_time:.1f}s)")

    if mlflow.active_run():
        mlflow.log_metrics({
            "eval_accuracy": acc,
            "eval_f1": float(f1),
            "eval_precision": float(p),
            "eval_recall": float(r),
            "train_time_sec": train_time,
        })

    to_dense = FunctionTransformer(methodcaller("toarray"), accept_sparse=True)
    pipeline = Pipeline([("tfidf", vectorizer), ("to_dense", to_dense), ("classifier", clf)])
    joblib.dump(pipeline, os.path.join(save_dir, "pipeline.joblib"))
    joblib.dump(split.label_encoder, os.path.join(save_dir, "label_encoder.joblib"))

    with open(os.path.join(save_dir, "config.json"), "w") as fh:
        json.dump(
            {
                "model_type": model_type,
                "classifier": clf_name,
                "input_column": input_column,
                "id2label": split.id2label,
                **_TFIDF_CONFIG,
                **_CLF_CONFIG[clf_name],
            },
            fh,
            indent=2,
        )

    print(f"[{model_type}] Saved to: {save_dir}")

    return {
        "model_type": model_type,
        "model_id": _CLF_IDS[clf_name],
        "save_dir": save_dir,
        "final_metrics": {
            "eval_accuracy": acc,
            "eval_f1": float(f1),
            "eval_precision": float(p),
            "eval_recall": float(r),
        },
        "label_encoder": split.label_encoder,
        "id2label": split.id2label,
        "num_labels": split.num_labels,
        "train_samples": len(split.train_df),
        "val_samples": len(split.val_df),
    }


def make_module(clf_name: str):
    """Return a module-like object for one sklearn classifier.

    The returned SimpleNamespace has the same interface as the transformer
    model modules (MODEL_TYPE, MODEL_ID, DEFAULT_CONFIG, train_stylometry_model)
    so main.py can treat every entry in _MODELS uniformly.
    """
    model_type = _MODULE_KEYS[clf_name]

    def train_stylometry_model(
        split: DataSplit,
        save_dir: str = None,
        results_dir: str = None,
        input_column: str = "asm-clean-data",
        **_,
    ) -> dict:
        return _train_single(
            clf_name=clf_name,
            split=split,
            save_dir=save_dir or f"saved_models/{model_type}",
            results_dir=results_dir or f"results/{model_type}",
            input_column=input_column,
        )

    ns = types.SimpleNamespace()
    ns.MODEL_TYPE = model_type
    ns.MODEL_ID = _CLF_IDS[clf_name]
    ns.DEFAULT_CONFIG = {**_TFIDF_CONFIG, **_CLF_CONFIG[clf_name]}
    ns.train_stylometry_model = train_stylometry_model
    return ns