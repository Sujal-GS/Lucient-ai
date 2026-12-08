"""Unified media loading (images + videos) and face cropping."""
import logging
import os
from typing import List, Optional, Tuple

import cv2
import numpy as np

from . import config
from .frames import probe_video, sample_frames

logger = logging.getLogger("lucent.media")

_cascade = None


def _cascade_clf():
    global _cascade
    if _cascade is None:
        _cascade = cv2.CascadeClassifier(config.HAARCASCADE_PATH)
    return _cascade


def media_kind(path: str) -> str:
    ext = os.path.splitext(path)[1].lower().lstrip(".")
    if ext in config.IMAGE_EXTENSIONS:
        return "image"
    if ext in config.VIDEO_EXTENSIONS:
        return "video"
    return "unknown"


def _image_metadata(path: str, img: np.ndarray) -> dict:
    h, w = img.shape[:2]
    has_exif = False
    fmt = os.path.splitext(path)[1].lower().lstrip(".")
    try:
        from PIL import Image

        with Image.open(path) as im:
            fmt = (im.format or fmt).lower()
            exif = getattr(im, "_getexif", lambda: None)()
            has_exif = bool(exif)
    except Exception:
        pass
    return {
        "fps": 0,
        "frame_count": 1,
        "width": w,
        "height": h,
        "duration_seconds": 0,
        "codec": fmt,
        "media_kind": "image",
        "has_exif": has_exif,
    }


def load_samples(path: str, sample_count: int) -> Tuple[List[np.ndarray], dict]:
    """Return (frames, tech_meta). Images yield a single frame."""
    kind = media_kind(path)
    if kind == "image":
        img = cv2.imread(path)
        if img is None:
            raise ValueError("Unable to read image file for analysis.")
        return [img], _image_metadata(path, img)

    meta = probe_video(path)
    meta["media_kind"] = "video"
    meta["has_exif"] = False
    frames = sample_frames(path, sample_count)
    return frames, meta


def detect_primary_face_bbox(frame_bgr: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """Return the largest detected face's raw (x, y, w, h) bounding box, or
    None. Same Haar params as training/preprocess_ffpp.py::detect_and_crop_face
    for consistency. Shared by crop_primary_face() (Visual signal) and
    temporal_forensics.py (face-vs-background region split) so both use one
    detection call/definition rather than duplicating cascade logic.
    """
    clf = _cascade_clf()
    if clf.empty():
        return None
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    faces = clf.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(50, 50))
    if len(faces) == 0:
        return None
    fx, fy, fw, fh = max(faces, key=lambda f: f[2] * f[3])
    return int(fx), int(fy), int(fw), int(fh)


def crop_primary_face(frame_bgr: np.ndarray, margin_scale: float = 1.25) -> Optional[np.ndarray]:
    """Return the largest detected face crop, square and margin-padded to
    EXACTLY match training/preprocess_ffpp.py::detect_and_crop_face (same
    Haar params, same square margin_scale formula). The corrected Xception
    checkpoint was trained exclusively on that crop geometry.

    Previously this used different Haar parameters (scaleFactor=1.15 vs
    training's 1.2, minSize 48 vs 50) and, more importantly, produced a
    NON-square crop (independent per-axis padding of the raw bounding box)
    that deepfake_model.py's `T.Resize((299, 299))` would then stretch/squash
    into a square -- a geometric distortion the model never saw during
    training, since training crops were already forced square before
    resizing. On real-world video with non-frontal or partially-occluded
    faces (where the Haar bbox aspect ratio deviates more from square), this
    mismatch is a plausible contributor to unreliable/inflated fake scores.
    """
    bbox = detect_primary_face_bbox(frame_bgr)
    if bbox is None:
        return None
    h, w = frame_bgr.shape[:2]
    fx, fy, fw, fh = bbox
    cx, cy = fx + fw / 2.0, fy + fh / 2.0
    side = max(fw, fh) * margin_scale

    x0 = max(0, int(cx - side / 2))
    y0 = max(0, int(cy - side / 2))
    x1 = min(w, int(cx + side / 2))
    y1 = min(h, int(cy + side / 2))

    crop = frame_bgr[y0:y1, x0:x1]
    return crop if crop.size else None
