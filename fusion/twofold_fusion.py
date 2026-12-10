"""
Two-fold cross-fitted soft-vote fusion: the numbers of the paper's fusion table.

Fuses XGBoost on TF-IDF features with a fine-tuned encoder,
P = w * P_TF + (1 - w) * P_enc, on the validation set:

  - TF / Enc. : each component alone on the full validation set
  - Fusion    : the validation set is split in half by prompt
                (GroupShuffleSplit, seed 42); each half is predicted with the
                w chosen by grid search on the other half
  - p         : exact McNemar test, fusion vs. the stronger component
  - Delta_25  : mean gain over the stronger component across 25 such splits
  - w         : median over the 25 splits of the w chosen on the first half

The encoder probabilities are read from a feature cache written by
classify.py (fusion/results/features/*.npz).

Usage:
    python fusion/twofold_fusion.py <backbone> <representation> <cache.npz>
e.g.
    python fusion/twofold_fusion.py codet5 simplified_asm \\
        fusion/results/features/simplified_asm__codet5__swlogit__<run-id>.npz
"""
import argparse
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GroupShuffleSplit
from xgboost import XGBClassifier

import classify as C

WEIGHTS = np.linspace(0.0, 1.0, 21)
SEED = 42


@dataclass
class FusionInputs:
    y: np.ndarray          # validation labels
    groups: np.ndarray     # validation prompts (grouping key of the halves)
    p_tf: np.ndarray       # XGBoost-on-TF-IDF class probabilities
    p_enc: np.ndarray      # encoder class probabilities
    id2label: dict


def load_inputs(backbone: str, representation: str, cache_path: str) -> FusionInputs:
    """Rebuild the shared split, fit the TF-IDF classifier, load the encoder cache."""
    C.configure(backbone, representation)
    split = C.prepare_and_split(C.load_dataset(), target_models=C.TARGET_MODELS,
                                min_tokens=C.MIN_TOKEN_COUNT, input_column=C.INPUT_COLUMN)
    vec = TfidfVectorizer(**C.TFIDF_CONFIG)
    x_train = vec.fit_transform(split.train_df[C.INPUT_COLUMN].tolist()).toarray()
    x_val = vec.transform(split.val_df[C.INPUT_COLUMN].tolist()).toarray()
    clf = XGBClassifier(n_estimators=400, max_depth=9, eval_metric="mlogloss", random_state=42)
    clf.fit(x_train, split.train_df["model_class"].to_numpy())

    y = split.val_df["model_class"].to_numpy()
    p_enc = np.load(cache_path)["probs_val"]
    if len(p_enc) != len(y):
        raise ValueError(f"cache has {len(p_enc)} validation rows, the split has {len(y)}; "
                         "re-run classify.py to rebuild it")
    return FusionInputs(y=y, groups=split.val_df["prompt"].to_numpy(),
                        p_tf=clf.predict_proba(x_val), p_enc=p_enc, id2label=split.id2label)


def blend(inp: FusionInputs, idx: np.ndarray, w: float) -> np.ndarray:
    return (w * inp.p_tf[idx] + (1 - w) * inp.p_enc[idx]).argmax(axis=1)


def twofold(inp: FusionInputs, seed: int = SEED) -> tuple[np.ndarray, list[float]]:
    """Predict each half with the w chosen on the other half.

    Returns the fused predictions for the whole validation set and the two
    weights (chosen on the first half, then on the second).
    """
    a, b = next(GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
                .split(inp.y, inp.y, groups=inp.groups))
    pred = np.empty(len(inp.y), dtype=int)
    weights = []
    for tune, apply in ((a, b), (b, a)):
        w = WEIGHTS[int(np.argmax([accuracy_score(inp.y[tune], blend(inp, tune, w))
                                   for w in WEIGHTS]))]
        weights.append(float(w))
        pred[apply] = blend(inp, apply, w)
    return pred, weights


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("backbone", choices=["bert", "codebert", "codet5"])
    ap.add_argument("representation", choices=list(C.REPRESENTATIONS))
    ap.add_argument("cache", help="feature cache (.npz) written by classify.py")
    args = ap.parse_args()

    inp = load_inputs(args.backbone, args.representation, args.cache)
    y = inp.y
    tf_pred, enc_pred = inp.p_tf.argmax(1), inp.p_enc.argmax(1)
    tf_acc, enc_acc = accuracy_score(y, tf_pred), accuracy_score(y, enc_pred)
    stronger_acc = max(tf_acc, enc_acc)
    stronger_pred, stronger = (tf_pred, "TF") if tf_acc >= enc_acc else (enc_pred, "Enc")

    fus_pred, ws = twofold(inp, SEED)
    fus_acc = accuracy_score(y, fus_pred)
    mc = C._mcnemar(y, fus_pred, stronger_pred)

    gains, first_half_ws = [], []
    for seed in range(C.N_SOFT_VOTE_REPEATS):
        pred, w_s = twofold(inp, seed)
        gains.append(accuracy_score(y, pred) - stronger_acc)
        first_half_ws.append(w_s[0])

    corrected = int(np.sum((enc_pred != y) & (fus_pred == y)))
    introduced = int(np.sum((enc_pred == y) & (fus_pred != y)))

    print("\n================ TWO-FOLD FUSION (fusion table) ================")
    print(f"N val              : {len(y)}")
    print(f"TF                 : {tf_acc*100:.2f}")
    print(f"Enc.               : {enc_acc*100:.2f}")
    print(f"w (median, 25 splits): {np.median(first_half_ws):.2f}")
    print(f"Fusion (seed {SEED})   : {fus_acc*100:.2f}   weights per half: "
          f"{', '.join(f'{w:.2f}' for w in ws)}")
    print(f"Delta vs {stronger:<3}       : {(fus_acc - stronger_acc)*100:+.2f}")
    print(f"McNemar            : b={mc['b']} c={mc['c']} p={mc['p_value']:.4f}")
    print(f"Mean Delta_25      : {np.mean(gains)*100:+.2f}  (wins {np.mean(np.array(gains) > 0):.0%})")
    print(f"vs encoder         : corrects {corrected} encoder errors, introduces {introduced}")


if __name__ == "__main__":
    main()
