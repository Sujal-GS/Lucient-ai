"""Fusion Calibration on the Validation Set (validation-only; no test leakage).

Consumes a pre-extracted signal CSV (see training/extract_signals.py -- run that
first) so expensive model inference is done once and cached. This script only
does statistics/fitting, which is fast and safe to re-run.

For each of the three raw signals (Visual, FFT, Provenance), all already on a
0-100 scale by construction, this:

  1. Reports the full distribution (min/max/mean/median/std/percentiles) so
     scale mismatches are visible before fitting anything.
  2. Evaluates each signal INDEPENDENTLY (AUROC + best-F1 threshold) so a weak
     or non-discriminative signal is caught before fusion, not hidden by it.
  3. Standardizes features (fit on validation only) and fits a proper
     LogisticRegression, then uses the model's actual predict_proba(fake) as
     the fused probability -- not a hand-rolled linear blend of coefficients.
     This directly fixes two prior bugs: (a) fusion.py previously ignored the
     fitted model and recombined raw scores with ad-hoc "weights", and
     (b) those weights were computed via `np.maximum(coef, 0.01)`, which
     silently floors any negative/near-zero coefficient and destroys sign
     information -- the root cause of the previous FFT=0.895 imbalance.
  4. Runs an ablation (Visual / Visual+FFT / Visual+FFT+Provenance) so we can
     see whether each added signal actually helps.
  5. Persists the fitted scaler + LogisticRegression as JSON
     (backend/models/fusion_calibration.json) for fusion.py to load at
     inference time, plus the human-readable threshold/contributions to .env.
"""
import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("calibrate_fusion")

FEATURES = ["visual_score", "fft_score", "provenance_score"]
PCTS = [5, 25, 50, 75, 95]


def describe_distributions(df: pd.DataFrame) -> dict:
    out = {}
    for col in FEATURES:
        v = df[col].values
        stats = {
            "min": float(np.min(v)), "max": float(np.max(v)),
            "mean": float(np.mean(v)), "median": float(np.median(v)),
            "std": float(np.std(v)),
            "percentiles": {str(p): float(np.percentile(v, p)) for p in PCTS},
        }
        out[col] = stats
        logger.info(
            "%-18s min=%.2f max=%.2f mean=%.2f median=%.2f std=%.2f p5=%.2f p95=%.2f",
            col, stats["min"], stats["max"], stats["mean"], stats["median"], stats["std"],
            stats["percentiles"]["5"], stats["percentiles"]["95"],
        )
    return out


def best_f1_threshold(y_true, scores, lo=0.0, hi=100.0, steps=201):
    best = {"threshold": 50.0, "f1": 0.0, "precision": 0.0, "recall": 0.0}
    for thr in np.linspace(lo, hi, steps):
        preds = (np.asarray(scores) >= thr).astype(int)
        f1 = f1_score(y_true, preds, zero_division=0)
        if f1 > best["f1"]:
            best = {
                "threshold": float(thr),
                "f1": float(f1),
                "precision": float(precision_score(y_true, preds, zero_division=0)),
                "recall": float(recall_score(y_true, preds, zero_division=0)),
            }
    return best


def evaluate_signal_independently(y_true, scores) -> dict:
    auroc = float(roc_auc_score(y_true, scores))
    best = best_f1_threshold(y_true, scores)
    return {"auroc": auroc, **best}


def fit_logreg(df: pd.DataFrame, feature_cols: list) -> dict:
    X = df[feature_cols].values
    y = df["y_true"].values

    scaler = StandardScaler()
    Xz = scaler.fit_transform(X)

    clf = LogisticRegression(fit_intercept=True, max_iter=1000)
    clf.fit(Xz, y)

    probs = clf.predict_proba(Xz)[:, 1]  # P(fake), the model's real output
    fused_0_100 = probs * 100.0

    auroc = float(roc_auc_score(y, probs))
    best = best_f1_threshold(y, fused_0_100)

    # Relative contribution: |coef_i| * std_i, normalized. This measures how
    # much each standardized feature actually moves the logit across the
    # observed data range -- a defensible way to report "contribution" without
    # implying raw coefficients are weights that sum to 1.
    impact = np.abs(clf.coef_[0]) * scaler.scale_
    contribution = impact / impact.sum() if impact.sum() > 0 else np.zeros_like(impact)

    return {
        "feature_cols": feature_cols,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "coef": clf.coef_[0].tolist(),
        "intercept": float(clf.intercept_[0]),
        "auroc": auroc,
        "threshold_0_100": best["threshold"],
        "f1": best["f1"],
        "precision": best["precision"],
        "recall": best["recall"],
        "relative_contribution": dict(zip(feature_cols, contribution.tolist())),
    }


def run_ablation(df: pd.DataFrame) -> dict:
    ablations = {
        "visual_only": ["visual_score"],
        "visual_fft": ["visual_score", "fft_score"],
        "visual_fft_provenance": ["visual_score", "fft_score", "provenance_score"],
    }
    results = {}
    for name, cols in ablations.items():
        fit = fit_logreg(df, cols)
        results[name] = {
            "features": cols,
            "auroc": fit["auroc"],
            "f1": fit["f1"],
            "precision": fit["precision"],
            "recall": fit["recall"],
            "relative_contribution": fit["relative_contribution"],
            # Frozen model params (fit on validation only) so the SAME
            # validation-calibrated model -- not a refit -- can be applied to
            # the held-out test set for a valid generalization check.
            "frozen_model": {
                "feature_cols": fit["feature_cols"],
                "scaler_mean": fit["scaler_mean"],
                "scaler_scale": fit["scaler_scale"],
                "coef": fit["coef"],
                "intercept": fit["intercept"],
                "threshold_0_100": fit["threshold_0_100"],
            },
        }
        logger.info("Ablation[%s] AUROC=%.4f F1=%.4f Prec=%.4f Rec=%.4f",
                     name, fit["auroc"], fit["f1"], fit["precision"], fit["recall"])
    return results


def calibrate(df: pd.DataFrame, out_env_path: str = None, out_json_path: str = None) -> dict:
    if len(df) == 0:
        raise ValueError("No valid calibration samples in the extracted signal CSV.")

    logger.info("--- Signal distributions (n=%d) ---", len(df))
    distributions = describe_distributions(df)

    logger.info("--- Independent per-signal performance ---")
    independent = {}
    for col in FEATURES:
        res = evaluate_signal_independently(df["y_true"].values, df[col].values)
        independent[col] = res
        logger.info("%-18s AUROC=%.4f best-F1=%.4f (thr=%.1f, prec=%.4f, rec=%.4f)",
                     col, res["auroc"], res["f1"], res["threshold"], res["precision"], res["recall"])

    logger.info("--- Ablation study ---")
    ablation = run_ablation(df)

    logger.info("--- Fitting full fusion (Visual + FFT + Provenance) ---")
    full_fit = fit_logreg(df, FEATURES)
    logger.info("Full fusion: AUROC=%.4f F1=%.4f (thr=%.1f) contribution=%s",
                 full_fit["auroc"], full_fit["f1"], full_fit["threshold_0_100"],
                 {k: round(v, 4) for k, v in full_fit["relative_contribution"].items()})

    calib_summary = {
        "n_samples": len(df),
        "distributions": distributions,
        "independent_signal_metrics": independent,
        "ablation": ablation,
        "fusion_model": full_fit,
    }

    # Baseline (single-model) decision threshold, calibrated independently on
    # the SAME validation data using ONLY the visual score -- this is what
    # scripts/run_benchmark.py's "baseline" system actually predicts with.
    # Previously the benchmark reused Lucent's fused-score threshold for the
    # baseline too (backend/lucent/benchmark/metrics.py), which is not a fair
    # per-system comparison even though Xception's separation made it look
    # harmless.
    baseline_threshold = independent["visual_score"]["threshold"]

    if out_json_path:
        Path(out_json_path).parent.mkdir(parents=True, exist_ok=True)
        with open(out_json_path, "w") as f:
            json.dump({
                "feature_cols": full_fit["feature_cols"],
                "scaler_mean": full_fit["scaler_mean"],
                "scaler_scale": full_fit["scaler_scale"],
                "coef": full_fit["coef"],
                "intercept": full_fit["intercept"],
                "threshold_0_100": full_fit["threshold_0_100"],
                "baseline_threshold_0_100": baseline_threshold,
                "relative_contribution": full_fit["relative_contribution"],
            }, f, indent=2)
        logger.info("Wrote fusion calibration artifact to %s", out_json_path)

    if out_env_path:
        env_file = Path(out_env_path)
        existing = env_file.read_text() if env_file.exists() else ""
        lines = [ln for ln in existing.splitlines()
                 if not ln.startswith(("VISUAL_WEIGHT", "FFT_WEIGHT", "PROVENANCE_WEIGHT",
                                        "CLASSIFY_THRESHOLD", "BASELINE_CLASSIFY_THRESHOLD",
                                        "# Calibrated", "# models/fusion_calibration.json",
                                        "# these *_WEIGHT"))]
        lines = [ln for ln in lines if ln.strip() != ""]
        rc = full_fit["relative_contribution"]
        lines += [
            "",
            "# Calibrated on Validation Set (informational only -- fusion.py uses",
            "# models/fusion_calibration.json for the actual scoring function;",
            "# these *_WEIGHT values are the relative-contribution figures for display).",
            f"VISUAL_WEIGHT={round(rc['visual_score'], 3)}",
            f"FFT_WEIGHT={round(rc['fft_score'], 3)}",
            f"PROVENANCE_WEIGHT={round(rc['provenance_score'], 3)}",
            f"CLASSIFY_THRESHOLD={round(full_fit['threshold_0_100'], 2)}",
            f"BASELINE_CLASSIFY_THRESHOLD={round(baseline_threshold, 2)}",
        ]
        env_file.write_text("\n".join(lines) + "\n")
        logger.info("Updated %s", out_env_path)

    return calib_summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calibrate Lucent multi-signal fusion")
    parser.add_argument("--signals-csv", type=str, required=True,
                         help="Output of training/extract_signals.py on manifest_val.csv")
    parser.add_argument("--env-file", type=str, default=".env")
    parser.add_argument("--json-out", type=str, default="models/fusion_calibration.json")
    args = parser.parse_args()

    df_feats = pd.read_csv(args.signals_csv)
    res = calibrate(df_feats, out_env_path=args.env_file, out_json_path=args.json_out)
    print(json.dumps(res, indent=2, default=str))
