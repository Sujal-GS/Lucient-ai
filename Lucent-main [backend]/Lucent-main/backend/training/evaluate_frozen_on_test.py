"""Apply the VALIDATION-fit ablation models (frozen scaler + LogisticRegression
params, from calibrate_fusion.py's --json-out / stdout summary) to the
held-out TEST signal CSV. This is a pure generalization check: no fitting,
normalization, or threshold selection happens against test data here -- every
number applied to test features was frozen on validation beforehand.
"""
import argparse
import json
import math

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def apply_frozen(df: pd.DataFrame, frozen: dict) -> dict:
    cols = frozen["feature_cols"]
    X = df[cols].values
    mean = np.array(frozen["scaler_mean"])
    scale = np.array(frozen["scaler_scale"])
    coef = np.array(frozen["coef"])
    intercept = frozen["intercept"]

    Z = (X - mean) / scale
    logits = intercept + Z @ coef
    probs = _sigmoid(logits)
    scores_0_100 = probs * 100.0

    y = df["y_true"].values
    thr = frozen["threshold_0_100"]
    preds = (scores_0_100 >= thr).astype(int)

    return {
        "auroc": float(roc_auc_score(y, probs)),
        "f1": float(f1_score(y, preds, zero_division=0)),
        "precision": float(precision_score(y, preds, zero_division=0)),
        "recall": float(recall_score(y, preds, zero_division=0)),
        "threshold_0_100_used": thr,
        "n": len(y),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-signals-csv", required=True)
    ap.add_argument("--calibration-summary-json", required=True,
                     help="stdout JSON from training/calibrate_fusion.py (contains ablation.*.frozen_model)")
    args = ap.parse_args()

    test_df = pd.read_csv(args.test_signals_csv)
    with open(args.calibration_summary_json) as f:
        calib = json.load(f)

    print(f"\n=== Ablation configurations applied (frozen, validation-fit) to held-out test set (n={len(test_df)}) ===")
    results = {}
    for name, ablation in calib["ablation"].items():
        res = apply_frozen(test_df, ablation["frozen_model"])
        results[name] = res
        print(f"{name:<25} F1={res['f1']:.4f}  AUROC={res['auroc']:.4f}  "
              f"Prec={res['precision']:.4f}  Rec={res['recall']:.4f}  (thr={res['threshold_0_100_used']:.1f}, n={res['n']})")

    print(json.dumps(results, indent=2))
