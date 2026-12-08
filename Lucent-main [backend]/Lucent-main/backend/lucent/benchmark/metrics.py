"""Classification metrics: precision, recall, F1, AUROC, accuracy."""
from typing import List, Optional

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .. import config


def compute(y_true: List[int], y_score: List[float], threshold: Optional[float] = None) -> dict:
    """y_true: 1=fake/0=real. y_score: P(fake) in [0,1]. Returns metric dict."""
    thr = (config.CLASSIFY_THRESHOLD / 100.0) if threshold is None else threshold
    y_pred = [1 if s >= thr else 0 for s in y_score]

    n = len(y_true)
    classes = set(y_true)
    metrics = {
        "n": n,
        "threshold": round(thr, 4),
        "precision": None,
        "recall": None,
        "f1": None,
        "auroc": None,
        "accuracy": None,
        "confusion": None,
    }
    if n == 0:
        return metrics

    metrics["accuracy"] = round(float(accuracy_score(y_true, y_pred)), 4)
    metrics["precision"] = round(float(precision_score(y_true, y_pred, zero_division=0)), 4)
    metrics["recall"] = round(float(recall_score(y_true, y_pred, zero_division=0)), 4)
    metrics["f1"] = round(float(f1_score(y_true, y_pred, zero_division=0)), 4)

    # AUROC needs both classes present.
    if len(classes) == 2:
        try:
            metrics["auroc"] = round(float(roc_auc_score(y_true, y_score)), 4)
        except ValueError:
            metrics["auroc"] = None

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    metrics["confusion"] = {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
    return metrics
