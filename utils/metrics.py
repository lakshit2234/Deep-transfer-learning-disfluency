"""
utils/metrics.py
================
IEEE-grade evaluation metrics for disfluency detection:
  - Macro F1-score          (primary metric)
  - UAR — Unweighted Average Recall
  - Per-class F1, Precision, Recall
  - AUC-ROC (OvR)
  - Cohen's Kappa
  - Confusion matrix
"""

import numpy as np
import torch
from sklearn.metrics import (
    f1_score, recall_score, precision_score,
    roc_auc_score, cohen_kappa_score,
    confusion_matrix, classification_report,
)
from typing import Dict, List, Optional


CLASS_NAMES = [
    "NoStutter",
    "Interjection",
    "Block",
    "Prolongation",
    "WordRepetition",
    "SoundRepetition",
]


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
    class_names: List[str] = CLASS_NAMES,
    verbose: bool = True,
) -> Dict[str, float]:
    """
    Compute full suite of IEEE-standard metrics.

    Args:
        y_true      : (N,) ground-truth integer labels
        y_pred      : (N,) predicted integer labels
        y_prob      : (N, C) softmax probabilities (optional, for AUC)
        class_names : list of class name strings
        verbose     : if True, print full classification report

    Returns:
        dict of metric_name → float value
    """
    results = {}

    # ── Core metrics ───────────────────────────────────────
    results["macro_f1"]    = f1_score(y_true, y_pred, average="macro",    zero_division=0)
    results["weighted_f1"] = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    results["micro_f1"]    = f1_score(y_true, y_pred, average="micro",    zero_division=0)
    results["accuracy"]    = (y_true == y_pred).mean()

    # UAR = Unweighted Average Recall (mean per-class recall)
    per_class_recall   = recall_score(y_true, y_pred, average=None, zero_division=0)
    results["UAR"]     = per_class_recall.mean()

    results["macro_precision"] = precision_score(y_true, y_pred, average="macro", zero_division=0)
    results["macro_recall"]    = recall_score(y_true, y_pred, average="macro",    zero_division=0)

    # Cohen's Kappa
    results["cohen_kappa"] = cohen_kappa_score(y_true, y_pred)

    # Per-class F1
    per_class_f1 = f1_score(y_true, y_pred, average=None, zero_division=0)
    for i, name in enumerate(class_names):
        results[f"f1_{name}"] = float(per_class_f1[i])

    # AUC-ROC (requires probabilities)
    if y_prob is not None:
        try:
            results["auc_roc_macro"] = roc_auc_score(
                y_true, y_prob, multi_class="ovr", average="macro"
            )
            results["auc_roc_weighted"] = roc_auc_score(
                y_true, y_prob, multi_class="ovr", average="weighted"
            )
        except Exception:
            results["auc_roc_macro"]    = 0.0
            results["auc_roc_weighted"] = 0.0

    # ── Verbose output ─────────────────────────────────────
    if verbose:
        print("\n" + "=" * 60)
        print("  Evaluation Results")
        print("=" * 60)
        print(f"  Macro F1     : {results['macro_f1']:.4f}   ← primary metric")
        print(f"  UAR          : {results['UAR']:.4f}")
        print(f"  Accuracy     : {results['accuracy']:.4f}")
        print(f"  Cohen's κ    : {results['cohen_kappa']:.4f}")
        if "auc_roc_macro" in results:
            print(f"  AUC-ROC      : {results['auc_roc_macro']:.4f}")
        print()
        print(classification_report(
            y_true, y_pred,
            target_names=class_names,
            digits=4,
            zero_division=0,
        ))

    return results


def collect_predictions(model, dataloader, device) -> Dict:
    """
    Run inference over a DataLoader, collect:
      - all predictions
      - all ground-truth labels
      - all softmax probabilities
    Returns dict ready for compute_metrics().
    """
    model.eval()
    all_preds  = []
    all_labels = []
    all_probs  = []

    with torch.no_grad():
        for batch in dataloader:
            mel, labels = batch
            mel = mel.to(device)

            logits = model(mel)
            probs  = torch.softmax(logits, dim=-1)
            preds  = probs.argmax(dim=-1)

            all_preds.append(preds.cpu())
            all_labels.append(labels.cpu())
            all_probs.append(probs.cpu())

    return {
        "y_true": torch.cat(all_labels).numpy(),
        "y_pred": torch.cat(all_preds).numpy(),
        "y_prob": torch.cat(all_probs).numpy(),
    }


def confusion_matrix_pretty(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str] = CLASS_NAMES,
) -> np.ndarray:
    """Returns normalised confusion matrix (row = true, col = predicted)."""
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    return cm_norm