"""
Confusion matrix of a two-fold cross-fitted fusion model (Fig. 3 of the paper).

Uses exactly the predictions behind the Fusion column of the fusion table
(twofold_fusion.py, seed 42), so the matrix's accuracy equals the table entry.

Usage:
    python fusion/fusion_confusion_matrix.py <backbone> <representation> <cache.npz> [--out DIR]
e.g. (Fig. 3, 64.32%)
    python fusion/fusion_confusion_matrix.py codet5 simplified_asm \\
        fusion/results/features/simplified_asm__codet5__swlogit__<run-id>.npz
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix

from twofold_fusion import load_inputs, twofold

FIGURES_DIR = Path(__file__).resolve().parent / "results" / "figures"

PRETTY = {
    "openai_gpt-5-mini": "GPT-5 Mini",
    "google_gemini-2__5-flash": "Gemini 2.5 Flash",
    "qwen_qwen3-coder": "Qwen 3 Coder",
    "meta-llama_llama-4-scout": "Llama 4 Scout",
    "x-ai_grok-code-fast-1": "Grok Code Fast",
}


def report(name: str, accuracy: float, cm: np.ndarray, labels: list[str]) -> None:
    """Print the matrix and the per-class recall with each class's main confusion."""
    print(f"\n=== {name}  accuracy = {accuracy * 100:.2f}% ===")
    print("  rows = true, cols = predicted")
    print("  " + " " * 18 + "".join(f"{l[:12]:>14}" for l in labels))
    for i, label in enumerate(labels):
        print(f"  {label:<18}" + "".join(f"{v:>14}" for v in cm[i]))

    recall = cm.diagonal() / cm.sum(axis=1) * 100
    print("  per-class recall, best to worst:")
    for i in np.argsort(-recall):
        off_diagonal = cm[i].copy()
        off_diagonal[i] = -1
        worst = int(np.argmax(off_diagonal))
        print(f"    {labels[i]:<18} {recall[i]:5.1f}%   most confused with "
              f"{labels[worst]} ({cm[i, worst]}/{cm[i].sum()})")


def plot(cm: np.ndarray, labels: list[str], path_stem: str) -> None:
    """Save the matrix as .eps/.pdf/.png: counts in the cells, colour = row share."""
    n = len(labels)
    pct = cm / cm.sum(axis=1, keepdims=True) * 100

    fig, ax = plt.subplots(figsize=(6.0, 5.2))
    im = ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
    for i in range(n):
        for j in range(n):
            # White text only where the cell is dark enough to need it.
            colour = "white" if pct[i, j] > 55 else "#1a1a1a"
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", color=colour, fontsize=10)

    ax.set_xticks(range(n), labels, rotation=35, ha="right", fontsize=9)
    ax.set_yticks(range(n), labels, fontsize=9)
    ax.set_xlabel("Predicted model", fontsize=10)
    ax.set_ylabel("True model", fontsize=10)
    for spine in ax.spines.values():
        spine.set_visible(False)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Share of true-class samples (%)", fontsize=9)
    cbar.ax.tick_params(labelsize=8)
    cbar.outline.set_visible(False)

    fig.tight_layout()
    for ext in ("eps", "pdf", "png"):
        fig.savefig(f"{path_stem}.{ext}", format=ext, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\n[*] wrote {path_stem}.{{eps,pdf,png}}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("backbone", choices=["bert", "codebert", "codet5"])
    ap.add_argument("representation")
    ap.add_argument("cache", help="feature cache (.npz) written by classify.py")
    ap.add_argument("--out", default=str(FIGURES_DIR), help="output directory")
    ap.add_argument("--name", default=None, help="output file stem")
    args = ap.parse_args()

    inp = load_inputs(args.backbone, args.representation, args.cache)
    fused, _ = twofold(inp)

    labels = [PRETTY[inp.id2label[i]] for i in range(len(inp.id2label))]
    cm = confusion_matrix(inp.y, fused)
    print(f"N val = {len(inp.y)}")
    report(f"Fusion {args.backbone} + XGBoost on {args.representation}",
           accuracy_score(inp.y, fused), cm, labels)
    for name, p in (("TF alone", inp.p_tf.argmax(1)), ("Encoder alone", inp.p_enc.argmax(1))):
        recall = confusion_matrix(inp.y, p).diagonal() / np.bincount(inp.y) * 100
        print(f"  {name:<14} recall: " + ", ".join(f"{l} {v:.1f}" for l, v in zip(labels, recall)))

    stem = args.name or f"confusion_matrix_fusion_{args.representation}_{args.backbone}"
    Path(args.out).mkdir(parents=True, exist_ok=True)
    plot(cm, labels, str(Path(args.out) / stem))


if __name__ == "__main__":
    main()
