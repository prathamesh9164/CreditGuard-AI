"""Metrics and threshold selection; the test partition never selects a threshold."""
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, log_loss, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score, precision_recall_curve)


def evaluate(y, probabilities, threshold=0.5):
    probs = np.clip(np.asarray(probabilities, dtype=float), 1e-15, 1.0 - 1e-15)
    predictions = (probs >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y, predictions)),
        "precision": float(precision_score(y, predictions, zero_division=0)),
        "recall": float(recall_score(y, predictions, zero_division=0)),
        "f1": float(f1_score(y, predictions, zero_division=0)),
        "mcc": float(matthews_corrcoef(y, predictions)),
        "roc_auc": float(roc_auc_score(y, probs)),
        "average_precision": float(average_precision_score(y, probs)),
        "brier_score": float(brier_score_loss(y, probs)),
        "log_loss": float(log_loss(y, probs, labels=[0, 1])),
        "confusion_matrix": confusion_matrix(y, predictions, labels=[0, 1]).tolist(),
        "rows": len(y), "default_rate": float(np.mean(y)), "threshold": float(threshold)
    }


def choose_threshold(y, probabilities, strategy="f1"):
    """Select decision threshold maximizing F1 ('f1') or overall accuracy ('accuracy')."""
    if strategy == "accuracy":
        thresholds = np.linspace(0.20, 0.80, 61)
        accs = [accuracy_score(y, (np.asarray(probabilities) >= t).astype(int)) for t in thresholds]
        return float(thresholds[int(np.argmax(accs))])
    precision, recall, thresholds = precision_recall_curve(y, probabilities)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[int(np.argmax(f1))])


def probability_shift(probabilities, reference_counts):
    """PSI on fixed probability bins: distribution change, not measured accuracy."""
    current = np.histogram(probabilities, bins=np.linspace(0, 1, 11))[0] + 0.5
    reference = np.asarray(reference_counts, dtype=float) + 0.5
    current, reference = current / current.sum(), reference / reference.sum()
    return float(np.sum((current - reference) * np.log(current / reference)))
