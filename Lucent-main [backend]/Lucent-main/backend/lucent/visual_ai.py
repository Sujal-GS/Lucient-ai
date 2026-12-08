"""Visual AI signal.

Primary path: a pretrained Hugging Face deepfake image classifier scores the
primary face crop (or whole frame) of each sampled frame; frame probabilities are
aggregated into a 0-100 suspicion score (0 = low evidence of manipulation,
100 = high evidence of manipulation).

Fallback path (model unavailable): classical OpenCV artefact heuristics — blending
seams, sharpness mismatch and edge density around the face region.
"""
import logging
from typing import List

import cv2
import numpy as np

from . import config, deepfake_model, media

logger = logging.getLogger("lucent.visual")

_cascade = None


def _get_cascade():
    global _cascade
    if _cascade is None:
        _cascade = cv2.CascadeClassifier(config.HAARCASCADE_PATH)
    return _cascade


def _clamp(v: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, v))


# --------------------------------------------------------------------------- #
# Deep-learning path
# --------------------------------------------------------------------------- #
def _analyze_with_model(frames: List[np.ndarray], clf) -> dict:
    # Only frames with an actual detected face are fed to the classifier.
    # Previously, a failed detection silently substituted the WHOLE frame
    # (background, desk, walls, ...) as if it were a face crop -- feeding a
    # classifier trained exclusively on tight 1.25x-margin face crops content
    # it has never seen, with undefined/unreliable output. On a real-world
    # video with partial face-detection coverage (dim lighting, motion blur,
    # off-angle poses), this silently corrupted a large fraction of the
    # per-frame predictions that then got averaged into the final score,
    # producing spuriously high "fake" scores unrelated to actual manipulation
    # evidence. `low_confidence` also only fired at exactly zero faces found,
    # so a case like 11/24 frames (54% missing) was reported as full-confidence.
    crops, faces_found, crop_dims, used_fallback_frame = [], 0, [], False
    total_frames = len(frames)
    for frame in frames:
        face = media.crop_primary_face(frame) if config.FACE_CROP_FOR_MODEL else None
        if face is not None:
            crops.append(face)
            crop_dims.append([int(face.shape[1]), int(face.shape[0])])  # [w, h]
            faces_found += 1

    probs = clf.predict_batch(crops)
    if not probs:
        return _analyze_heuristic(frames)

    arr = np.array(probs) * 100.0
    # Emphasise the more suspicious frames without letting one outlier dominate.
    score = _clamp(float(0.6 * arr.mean() + 0.4 * np.percentile(arr, 80)))
    coverage = faces_found / total_frames if total_frames else 0.0
    low_confidence = coverage < config.MIN_FACE_COVERAGE

    if score >= 75:
        finding = "Strong manipulation indicators: the deepfake classifier assigns high fake probability across facial frames."
    elif score >= 50:
        finding = "Moderate manipulation indicators: the deepfake classifier flags several facial frames as likely synthetic."
    elif score >= 25:
        finding = "Minor manipulation likelihood reported by the deepfake classifier."
    else:
        finding = "Facial frames are classified as authentic by the deepfake classifier."

    if low_confidence:
        finding += (
            f" Note: a clear face was only detected in {faces_found} of {total_frames} sampled frames; "
            "this result has reduced confidence."
        )

    return {
        "score": round(score, 1),
        "finding": finding,
        "frames_analyzed": len(probs),
        "faces_found": faces_found,
        "frames_skipped": total_frames - len(probs),
        "method": "deep-learning",
        "model_id": clf.model_id,
        "mean_fake_prob": round(float(arr.mean()) / 100.0, 4),
        "available": True,
        "low_confidence": low_confidence,
        # Forensic debug fields (always computed -- cheap; only surfaced in
        # the API response when pipeline.run_analysis(debug=True)).
        "_debug": {
            "total_frames_sampled": total_frames,
            "faces_found": faces_found,
            "face_coverage_pct": round(coverage * 100.0, 1),
            "frames_skipped_no_face": total_frames - faces_found,
            "per_frame_fake_prob": [round(float(p), 4) for p in probs],
            "mean_fake_prob": round(float(arr.mean()) / 100.0, 4),
            "median_fake_prob": round(float(np.median(arr)) / 100.0, 4),
            "min_fake_prob": round(float(arr.min()) / 100.0, 4),
            "max_fake_prob": round(float(arr.max()) / 100.0, 4),
            "frames_classified_fake": int(np.sum(arr >= 50.0)),
            "frames_classified_real": int(np.sum(arr < 50.0)),
            "face_crop_dims_wh": crop_dims,
            "preprocessing_input_size": getattr(clf, "input_size", None),
            "used_fallback_background_frame": used_fallback_frame,  # always False post-fix; kept to make the fix verifiable
            "aggregation_method": "0.6*mean + 0.4*p80(per-frame fake prob)",
        },
    }


# --------------------------------------------------------------------------- #
# Heuristic fallback path
# --------------------------------------------------------------------------- #
def _largest_face(gray: np.ndarray):
    cascade = _get_cascade()
    if cascade.empty():
        return None
    faces = cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(48, 48))
    if len(faces) == 0:
        return None
    return max(faces, key=lambda f: f[2] * f[3])


def _laplacian_var(img: np.ndarray) -> float:
    return float(cv2.Laplacian(img, cv2.CV_64F).var())


def _frame_suspicion(frame: np.ndarray):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    face = _largest_face(gray)
    if face is None:
        return None, False

    x, y, w, h = [int(v) for v in face]
    face_gray = gray[y : y + h, x : x + w]
    if face_gray.size == 0:
        return None, False

    face_sharp = _laplacian_var(face_gray)
    pad = int(0.4 * max(w, h))
    bg = gray.copy()
    bg[y : y + h, x : x + w] = 0
    bg_sharp = _laplacian_var(bg[max(0, y - pad) : y + h + pad, max(0, x - pad) : x + w + pad])
    ratio = (face_sharp + 1.0) / (bg_sharp + 1.0)
    mismatch = abs(np.log(ratio + 1e-6))
    mismatch_score = _clamp(mismatch * 45.0)

    face_bgr = frame[y : y + h, x : x + w]
    edges = cv2.Canny(cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY), 80, 180)
    border = np.zeros_like(edges)
    t = max(2, int(0.08 * min(w, h)))
    border[:t, :] = 1; border[-t:, :] = 1; border[:, :t] = 1; border[:, -t:] = 1
    boundary_edge_density = float(edges[border == 1].mean()) / 255.0
    seam_score = _clamp(boundary_edge_density * 260.0)

    b, g_, r = cv2.split(face_bgr.astype(np.float32))
    chan_std = np.std([b.std(), g_.std(), r.std()])
    noise_score = _clamp((chan_std - 6.0) * 4.0)

    smooth_score = _clamp((60.0 - min(face_sharp, 60.0)) * 0.8)

    score = _clamp(0.34 * mismatch_score + 0.30 * seam_score + 0.18 * noise_score + 0.18 * smooth_score)
    return score, True


def _analyze_heuristic(frames: List[np.ndarray]) -> dict:
    per_frame, faces_found, skipped = [], 0, 0
    for frame in frames:
        try:
            score, has_face = _frame_suspicion(frame)
        except Exception as exc:
            logger.warning("Visual frame error: %s", exc)
            score, has_face = None, False
        if has_face and score is not None:
            per_frame.append(score)
            faces_found += 1
        else:
            skipped += 1

    if faces_found == 0:
        return {
            "score": 30.0,
            "finding": "Insufficient facial evidence: no clear faces detected, so the visual deepfake signal could not be evaluated with confidence.",
            "frames_analyzed": len(frames),
            "faces_found": 0,
            "frames_skipped": skipped,
            "method": "heuristic",
            "available": True,
            "low_confidence": True,
        }

    arr = np.array(per_frame)
    score = _clamp(float(0.6 * np.mean(arr) + 0.4 * np.percentile(arr, 80)))

    if score >= 75:
        finding = "Strong manipulation indicators: facial regions show significant blending, sharpness and edge inconsistencies associated with synthetic or face-swapped media."
    elif score >= 50:
        finding = "Moderate manipulation indicators detected in facial regions (sharpness mismatch and boundary artefacts consistent with possible manipulation)."
    elif score >= 25:
        finding = "Minor facial irregularities observed; limited evidence of manipulation."
    else:
        finding = "Facial regions appear internally consistent with no notable manipulation artefacts."

    return {
        "score": round(score, 1),
        "finding": finding,
        "frames_analyzed": faces_found,
        "faces_found": faces_found,
        "frames_skipped": skipped,
        "method": "heuristic",
        "available": True,
        "low_confidence": False,
    }


def analyze(frames: List[np.ndarray]) -> dict:
    if config.USE_DL_MODEL:
        clf = deepfake_model.get_model(config.VISUAL_MODEL_ID)
        if clf is not None:
            try:
                return _analyze_with_model(frames, clf)
            except Exception as exc:
                logger.error("Deep-learning visual path failed, falling back: %s", exc)
    return _analyze_heuristic(frames)
