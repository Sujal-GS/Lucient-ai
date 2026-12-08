"""Robustness perturbations: compression, resize, gaussian noise.

Each perturbation reads the source media and writes a transformed copy into
`work_dir`, returning the new path. Images and videos are both supported. Video
transforms are frame-wise and capped for speed.
"""
import logging
import os
from typing import Callable, Dict

import cv2
import numpy as np

from .. import media

logger = logging.getLogger("lucent.benchmark.perturb")

_MAX_VIDEO_FRAMES = 300


def _jpeg_recompress(img: np.ndarray, quality: int = 50) -> np.ndarray:
    ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return img
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


def _downscale(img: np.ndarray, target: int = 128) -> np.ndarray:
    h, w = img.shape[:2]
    small = cv2.resize(img, (target, target), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def _add_noise(img: np.ndarray, sigma_normalized: float = 0.03) -> np.ndarray:
    sigma_255 = sigma_normalized * 255.0
    noise = np.random.normal(0, sigma_255, img.shape).astype(np.float32)
    out = img.astype(np.float32) + noise
    return np.clip(out, 0, 255).astype(np.uint8)


# Parameters match the benchmark spec exactly: JPEG Q=50, downscale to 128x128
# (then upsample back so model input size is unchanged), Gaussian noise
# sigma=0.03 on a [0,1]-normalized scale (converted to 0-255 for uint8 images).
_FRAME_OPS: Dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "compression": lambda im: _jpeg_recompress(im, 50),
    "resize": lambda im: _downscale(im, 128),
    "noise": lambda im: _add_noise(im, 0.03),
}


def apply(path: str, condition: str, work_dir: str) -> str:
    """Return a path to a perturbed copy of `path` for the given condition."""
    if condition == "clean":
        return path
    op = _FRAME_OPS[condition]
    os.makedirs(work_dir, exist_ok=True)
    kind = media.media_kind(path)
    base = os.path.splitext(os.path.basename(path))[0]

    if kind == "image":
        img = cv2.imread(path)
        out = op(img)
        dst = os.path.join(work_dir, f"{base}__{condition}.png")
        cv2.imwrite(dst, out)
        return dst

    # video: transform frames and re-encode
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    dst = os.path.join(work_dir, f"{base}__{condition}.mp4")
    writer = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    n = 0
    while n < _MAX_VIDEO_FRAMES:
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(op(frame))
        n += 1
    cap.release()
    writer.release()
    return dst


CONDITIONS = ["clean", "compression", "resize", "noise"]
