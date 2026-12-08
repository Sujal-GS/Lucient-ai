"""Temporal Consistency Analysis ("Temporal Forensics").

NOT a trained deepfake classifier and NOT included in the calibrated
Visual/FFT/Provenance fusion (see fusion.py) -- it is a new, UNCALIBRATED,
hand-specified heuristic displayed as independent evidence until it has
actually been validated (on labeled data) to add predictive value. Do not
present its output as a percentage confidence of being fake.

Method (OpenCV dense optical flow only -- no new dependencies, no facial
landmarks):

  1. Face-vs-background motion coherence: for each consecutive sampled-frame
     pair with a detected face in both, compute Farneback dense optical flow
     across the full frame, then compare the mean flow vector inside the face
     bounding box against the mean flow vector in the rest of the frame via
     cosine similarity. Real handheld/camera-captured video generally couples
     face and background motion to some degree (shared camera motion, shared
     physical scene); image-to-video generation often animates the face
     largely independently of the (sometimes near-static) background, which
     this can register as low coherence.
  2. Temporal flicker: frame-to-frame variance in face-region flow magnitude,
     relative to its mean -- catches unnaturally jumpy OR unnaturally
     uniform/looping motion.

Both are combined into a single 0-100 "temporal anomaly" score with
hand-specified (not fit/calibrated) weights, exactly as fft_analysis.py's
score is a hand-specified heuristic rather than a trained model.
"""
import logging
from typing import List, Optional, Tuple

import cv2
import numpy as np

from . import media

logger = logging.getLogger("lucent.temporal")

_FLOW_RESIZE_WIDTH = 320  # downscale before flow computation for speed


def _clamp(v: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, v))


def _resize_for_flow(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    if w <= _FLOW_RESIZE_WIDTH:
        return frame
    scale = _FLOW_RESIZE_WIDTH / w
    return cv2.resize(frame, (int(w * scale), max(1, int(h * scale))))


def _scale_bbox(bbox: Tuple[int, int, int, int], orig_shape, new_shape) -> Tuple[int, int, int, int]:
    oh, ow = orig_shape[:2]
    nh, nw = new_shape[:2]
    sx, sy = nw / ow, nh / oh
    x, y, w, h = bbox
    return int(x * sx), int(y * sy), int(w * sx), int(h * sy)


def _unavailable(reason: str) -> dict:
    return {
        "score": 30.0,
        "finding": reason,
        "available": True,
        "low_confidence": True,
        "pairs_analyzed": 0,
    }


def analyze(frames: List[np.ndarray]) -> dict:
    if len(frames) < 2:
        return _unavailable("Insufficient frames for temporal analysis (at least 2 required).")

    coherences: List[float] = []
    face_flow_mags: List[float] = []
    pair_records = []

    prev_gray: Optional[np.ndarray] = None

    for frame in frames:
        bbox = media.detect_primary_face_bbox(frame)
        small = _resize_for_flow(frame)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        if prev_gray is not None and bbox is not None and prev_gray.shape == gray.shape:
            try:
                flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            except cv2.error as exc:
                logger.warning("Optical flow failed on a frame pair: %s", exc)
                prev_gray = gray
                continue

            H, W = flow.shape[:2]
            fx, fy, fw, fh = _scale_bbox(bbox, frame.shape, small.shape)
            fx, fy = max(0, fx), max(0, fy)
            fx2, fy2 = min(W, fx + fw), min(H, fy + fh)

            face_mask = np.zeros((H, W), dtype=bool)
            if fx2 > fx and fy2 > fy:
                face_mask[fy:fy2, fx:fx2] = True

            if face_mask.sum() > 0 and (~face_mask).sum() > 0:
                face_mean = flow[face_mask].mean(axis=0)
                bg_mean = flow[~face_mask].mean(axis=0)
                face_mag = float(np.linalg.norm(face_mean))
                bg_mag = float(np.linalg.norm(bg_mean))
                face_flow_mags.append(face_mag)

                cos_sim = None
                if face_mag > 1e-3 and bg_mag > 1e-3:
                    cos_sim = float(np.dot(face_mean, bg_mean) / (face_mag * bg_mag))
                    coherences.append(cos_sim)
                pair_records.append({"face_flow_mag": round(face_mag, 4), "bg_flow_mag": round(bg_mag, 4),
                                      "coherence": round(cos_sim, 4) if cos_sim is not None else None})

        prev_gray = gray

    pairs_analyzed = len(pair_records)
    if pairs_analyzed == 0:
        return _unavailable("Temporal analysis could not be completed (no consecutive frame pairs with a detected face).")

    mean_coherence = float(np.mean(coherences)) if coherences else None
    mean_flow_mag = float(np.mean(face_flow_mags)) if face_flow_mags else 0.0
    flow_std = float(np.std(face_flow_mags)) if len(face_flow_mags) > 1 else 0.0
    jitter_ratio = (flow_std / mean_flow_mag) if mean_flow_mag > 1e-3 else 0.0

    # ---- Heuristic, hand-specified, UNCALIBRATED 0-100 mapping ---------------
    if mean_coherence is not None:
        # coherence in [-1, 1]; 1 = perfectly coupled motion, -1 = opposite.
        coherence_score = _clamp((1.0 - mean_coherence) / 2.0 * 100.0)
    else:
        coherence_score = 30.0  # motion too small in one region to judge coherence; neutral, not "anomalous"
    jitter_score = _clamp(jitter_ratio * 50.0)
    score = _clamp(0.7 * coherence_score + 0.3 * jitter_score)

    if score >= 67:
        level, finding = "HIGH ANOMALY", (
            "Face motion shows low coherence with surrounding background motion and/or high frame-to-frame "
            "jitter -- a pattern consistent with, but not proof of, synthetically generated or composited motion."
        )
    elif score >= 34:
        level, finding = "MODERATE ANOMALY", (
            "Some inconsistency observed between facial motion and background motion across sampled frames."
        )
    else:
        level, finding = "LOW ANOMALY", (
            "Facial motion is broadly consistent with surrounding scene motion across sampled frames."
        )

    return {
        "score": round(score, 1),
        "level": level,
        "finding": finding,
        "pairs_analyzed": pairs_analyzed,
        "mean_face_background_coherence": round(mean_coherence, 4) if mean_coherence is not None else None,
        "mean_face_flow_magnitude": round(mean_flow_mag, 4),
        "jitter_ratio": round(jitter_ratio, 4),
        "available": True,
        "low_confidence": pairs_analyzed < 3,
        "_debug": {"pair_records": pair_records, "method": "farneback_optical_flow_face_vs_background_coherence"},
    }
