"""Phase 3B: Configurable & Deterministic Frame Extraction Module.

Decodes video files using OpenCV, extracts uniformly-spaced frames,
and produces collision-safe naming metadata without modifying raw videos.
"""

import os
import cv2
import logging
from pathlib import Path
from typing import List, Tuple, Dict, Optional, Union
import numpy as np

from .config import PreprocessingConfig

logger = logging.getLogger("preprocessing_pipeline.extract_frames")


def get_uniform_frame_indices(total_frames: int, num_samples: int) -> np.ndarray:
    """Computes exact, deterministic, uniformly-spaced integer frame indices.
    
    Example: total_frames=300, num_samples=8 -> [0, 42, 85, 128, 171, 213, 256, 299]
    """
    if total_frames <= 0 or num_samples <= 0:
        return np.array([], dtype=int)
    if num_samples >= total_frames:
        return np.arange(total_frames, dtype=int)
    
    # np.linspace guarantees exact endpoints [0, total_frames - 1] and equal spacing
    indices = np.linspace(0, total_frames - 1, num_samples, dtype=int)
    # Ensure strictly unique and sorted
    return np.unique(indices)


def get_video_metadata(cap: cv2.VideoCapture, video_path: str) -> Dict[str, Union[int, float, str, bool]]:
    """Extracts container metadata from an open cv2.VideoCapture instance."""
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
    codec = "".join([chr((fourcc_int >> 8 * i) & 0xFF) for i in range(4)]).strip()

    return {
        "file_path": str(video_path),
        "total_frames": total_frames,
        "fps": fps if fps > 0 else 0.0,
        "width": width,
        "height": height,
        "codec": codec if codec else "unknown",
        "is_readable": total_frames > 0 and width > 0 and height > 0
    }


def extract_frames_from_video(
    video_path: Union[str, Path],
    num_frames: int = 8,
    strategy: str = "uniform"
) -> Tuple[List[Tuple[int, np.ndarray]], Dict]:
    """Extracts deterministic frame samples from a video file.
    
    Returns:
        tuple: (list of (frame_number, frame_bgr_array), video_metadata_dict)
    """
    v_path = str(video_path)
    if not os.path.exists(v_path):
        logger.error("Video file does not exist: %s", v_path)
        return [], {"file_path": v_path, "is_readable": False, "error": "File not found"}

    cap = cv2.VideoCapture(v_path)
    if not cap.isOpened():
        logger.error("Failed to open video container: %s", v_path)
        return [], {"file_path": v_path, "is_readable": False, "error": "cv2.VideoCapture open failed"}

    meta = get_video_metadata(cap, v_path)
    total_frames = meta["total_frames"]

    if not meta["is_readable"] or total_frames <= 0:
        logger.warning("Unreadable or empty video: %s (total_frames=%d)", v_path, total_frames)
        cap.release()
        return [], meta

    # Determine target frame numbers
    if strategy == "uniform":
        target_indices = get_uniform_frame_indices(total_frames, num_frames)
    elif strategy == "first_n":
        target_indices = np.arange(min(num_frames, total_frames), dtype=int)
    else:
        target_indices = get_uniform_frame_indices(total_frames, num_frames)

    extracted_frames = []
    for f_idx in target_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f_idx))
        ret, frame = cap.read()
        if ret and frame is not None and frame.size > 0:
            extracted_frames.append((int(f_idx), frame))
        else:
            logger.warning("Failed to decode frame %d from %s", f_idx, v_path)

    cap.release()
    meta["frames_extracted_count"] = len(extracted_frames)
    return extracted_frames, meta


def generate_collision_safe_stem(video_path: Union[str, Path], manipulation: Optional[str] = None) -> str:
    """Constructs unique filename stem preventing manipulation-type collisions.
    
    e.g. video_path='Deepfakes/000_003.mp4', manipulation='Deepfakes'
         -> 'Deepfakes_000_003'
    """
    raw_stem = Path(video_path).stem
    parent_name = Path(video_path).parent.name
    
    manip = manipulation or (parent_name if parent_name not in ["", ".", ".."] else "original")
    if manip.lower() in ["original", "real"]:
        return f"real_{raw_stem}"
    return f"{manip}_{raw_stem}"


def save_raw_frames(
    frames: List[Tuple[int, np.ndarray]],
    output_dir: Path,
    base_stem: str,
    quality: int = 95
) -> List[Dict]:
    """Saves extracted frames to disk with standardized collision-safe naming.
    
    Format: {base_stem}_f{frame_number:05d}.jpg
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_records = []
    
    for frame_number, frame_bgr in frames:
        filename = f"{base_stem}_f{frame_number:05d}.jpg"
        save_path = output_dir / filename
        cv2.imwrite(str(save_path), frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
        
        saved_records.append({
            "image_path": str(save_path),
            "filename": filename,
            "frame_number": frame_number,
            "width": frame_bgr.shape[1],
            "height": frame_bgr.shape[0]
        })
        
    return saved_records
