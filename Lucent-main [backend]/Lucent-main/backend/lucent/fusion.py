"""Evidence fusion engine.

Combines the three normalised (0-100) signal scores into a single P(fake)-based
final score using a logistic-regression model calibrated on the validation set
(see training/calibrate_fusion.py) and persisted to
backend/models/fusion_calibration.json.

Previously this module recombined raw scores with weights hand-derived from
`np.maximum(coef_, 0.01)` -- a step that floors negative/near-zero coefficients
and silently discards sign information, and it never actually used the fitted
model's predict_proba(). That produced a fused figure that was neither the
fitted model's output nor an interpretable weighted average. This version
applies the actual fitted logistic function: standardize each score with the
persisted scaler, then P(fake) = sigmoid(intercept + coef . z).

If a signal is unavailable, its z-score is treated as 0 (i.e. imputed at the
validation-set mean) so it contributes nothing beyond the intercept, rather
than renormalising weights over a different, uncalibrated function.
"""
import json
import logging
import math
from typing import Optional

from . import config

logger = logging.getLogger("lucent.fusion")

_CALIBRATION = None
_CALIBRATION_LOADED = False


def _load_calibration() -> Optional[dict]:
    global _CALIBRATION, _CALIBRATION_LOADED
    if _CALIBRATION_LOADED:
        return _CALIBRATION
    _CALIBRATION_LOADED = True
    path = config.MODELS_DIR / "fusion_calibration.json"
    if not path.exists():
        logger.warning("No fusion calibration found at %s; falling back to uncalibrated "
                        "equal-weighted average. Run training/calibrate_fusion.py.", path)
        return None
    with open(path) as f:
        _CALIBRATION = json.load(f)
    return _CALIBRATION


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _fuse_calibrated(calib: dict, visual, fft, provenance) -> tuple:
    raw = {"visual_score": visual, "fft_score": fft, "provenance_score": provenance}
    used = [name.replace("_score", "") for name, val in raw.items() if val is not None]
    if not used:
        return 0.0, [], {}, {}

    logit = calib["intercept"]
    z_scores = {}
    for name, mean, scale, coef in zip(calib["feature_cols"], calib["scaler_mean"],
                                        calib["scaler_scale"], calib["coef"]):
        val = raw[name]
        z = 0.0 if val is None else (val - mean) / scale  # missing -> impute at val-mean
        z_scores[name] = round(z, 4)
        logit += coef * z

    prob_fake = _sigmoid(logit)
    final_score = round(max(0.0, min(100.0, prob_fake * 100.0)), 2)
    applied = {k.replace("_score", ""): round(v, 4) for k, v in calib["relative_contribution"].items()
               if k.replace("_score", "") in used}
    debug = {
        "raw_scores": raw,
        "standardized_features": z_scores,
        "scaler_mean": calib["scaler_mean"],
        "scaler_scale": calib["scaler_scale"],
        "coef": calib["coef"],
        "intercept": calib["intercept"],
        "logit": round(logit, 6),
        "fusion_probability": round(prob_fake, 6),
        "threshold_0_100": calib["threshold_0_100"],
        "calibration_source": "models/fusion_calibration.json (frozen, validation-fit)",
    }
    return final_score, used, applied, debug


def _fuse_fallback(visual, fft, provenance) -> tuple:
    signals = [("visual", visual), ("fft", fft), ("provenance", provenance)]
    active = [(name, score) for name, score in signals if score is not None]
    if not active:
        return 0.0, [], {}, {}
    final_score = round(max(0.0, min(100.0, sum(s for _, s in active) / len(active))), 2)
    used = [name for name, _ in active]
    applied = {name: round(1.0 / len(active), 4) for name, _ in active}
    debug = {"calibration_source": "NONE -- models/fusion_calibration.json missing, using uncalibrated equal-weight average"}
    return final_score, used, applied, debug


def fuse(
    visual_score: Optional[float],
    fft_score: Optional[float],
    provenance_score: Optional[float],
) -> dict:
    calib = _load_calibration()
    if calib is not None:
        final_score, used, applied, debug = _fuse_calibrated(calib, visual_score, fft_score, provenance_score)
    else:
        final_score, used, applied, debug = _fuse_fallback(visual_score, fft_score, provenance_score)

    tier = config.classify_risk(final_score)

    return {
        "relative_contribution": applied,
        "applied_weights": applied,  # kept for backward-compat with existing callers/frontend
        "final_score": final_score,
        "risk_tier": tier,
        "risk_label": config.RISK_LABELS[tier],
        "signals_used": used,
        "calibrated": calib is not None,
        "_debug": debug,
    }
