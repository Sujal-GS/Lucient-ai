"""Video frame sampling utilities shared across analysis services."""
import logging
from typing import List

import cv2
import numpy as np

logger = logging.getLogger("lucent.frames")


def probe_video(path: str) -> dict:
    """Return basic technical metadata about a video via OpenCV."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        cap.release()
        raise ValueError("Unable to open video file for analysis.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
    codec = "".join([chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4)]).strip()
    cap.release()
    duration = (frame_count / fps) if fps > 0 else 0.0
    return {
        "fps": round(fps, 3),
        "frame_count": frame_count,
        "width": width,
        "height": height,
        "duration_seconds": round(duration, 2),
        "codec": codec if codec.isprintable() else "unknown",
    }


def sample_frames(path: str, sample_count: int) -> List[np.ndarray]:
    """Uniformly sample `sample_count` frames across the whole video.

    Returns BGR frames. Falls back to sequential reads when the video has no
    reliable frame count.
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        cap.release()
        raise ValueError("Unable to open video file for analysis.")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frames: List[np.ndarray] = []

    if total > 0:
        indices = np.linspace(0, max(total - 1, 0), num=min(sample_count, total), dtype=int)
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if ok and frame is not None:
                frames.append(frame)
    else:
        # Unknown length: read sequentially up to a bounded number of frames.
        read = 0
        while read < sample_count * 4 and len(frames) < sample_count:
            ok, frame = cap.read()
            if not ok:
                break
            if read % 4 == 0:
                frames.append(frame)
            read += 1

    cap.release()
    logger.info("Sampled %d frames from video (declared total=%d)", len(frames), total)
    return frames
