"""Prediction functions for the two systems under comparison.

- lucent_predict:  full multi-signal pipeline -> final fused suspicion -> P(fake).
- baseline_predict: single deepfake detector applied to sampled frames/faces,
  averaged -> P(fake). Represents the traditional single-model approach
  (configurable via BASELINE_MODEL_ID; defaults to the same detector so the
  benchmark isolates the contribution of Lucent's fusion layer).
"""
import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .. import config, deepfake_model, media, pipeline

logger = logging.getLogger("lucent.benchmark.predictors")


@dataclass
class Prediction:
    prob_fake: float          # [0, 1]
    ok: bool
    detail: Optional[dict] = None


def lucent_predict(path: str) -> Prediction:
    """Run the full Lucent pipeline and map final suspicion to P(fake)."""
    try:
        result = pipeline.run_analysis("BENCH", path, path.split("/")[-1], "")
        final = result["scores"]["final"]
        return Prediction(prob_fake=float(final) / 100.0, ok=True, detail=result["scores"])
    except Exception as exc:
        logger.warning("lucent_predict failed for %s: %s", path, exc)
        return Prediction(prob_fake=0.0, ok=False)


def baseline_predict(path: str) -> Prediction:
    """Single-model baseline: mean deepfake probability over sampled frames."""
    clf = deepfake_model.get_model(config.BASELINE_MODEL_ID)
    if clf is None:
        return Prediction(prob_fake=0.0, ok=False)
    try:
        frames, _ = media.load_samples(path, config.FRAME_SAMPLE_COUNT)
        if not frames:
            return Prediction(prob_fake=0.0, ok=False)
        crops = []
        for f in frames:
            face = media.crop_primary_face(f) if config.FACE_CROP_FOR_MODEL else None
            crops.append(face if face is not None else f)
        probs = clf.predict_batch(crops)
        if not probs:
            return Prediction(prob_fake=0.0, ok=False)
        return Prediction(prob_fake=float(np.mean(probs)), ok=True,
                          detail={"model_id": clf.model_id, "frames": len(probs)})
    except Exception as exc:
        logger.warning("baseline_predict failed for %s: %s", path, exc)
        return Prediction(prob_fake=0.0, ok=False)
