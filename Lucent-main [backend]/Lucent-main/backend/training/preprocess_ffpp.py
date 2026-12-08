"""FaceForensics++ (C23) Fast Face Extraction and Split Pipeline.

Splits data strictly by source video identity to ensure ZERO frame/identity leakage:
- Train: IDs 000-719 (720 identities)
- Val:   IDs 720-859 (140 identities)
- Test:  IDs 860-999 (140 identities)

Uses multi-threading and OpenCV Haar/MTCNN with context padding to extract and save cropped faces.
"""

import os
import cv2
import glob
import logging
import argparse
import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("preprocess_ffpp")


def get_source_id(filename: str) -> Optional[int]:
    """Extract primary source identity integer from video filename.
    e.g. '042.mp4' -> 42, '042_084.mp4' -> 42
    """
    stem = Path(filename).stem
    parts = stem.split("_")
    try:
        return int(parts[0])
    except (ValueError, IndexError):
        return None


def get_split(source_id: int) -> str:
    """Standard FaceForensics++ benchmark partition."""
    if source_id < 720:
        return "train"
    elif source_id < 860:
        return "val"
    else:
        return "test"


def detect_and_crop_face(frame_bgr: np.ndarray, cascade, target_size: int = 299, margin_scale: float = 1.25) -> np.ndarray:
    h, w, _ = frame_bgr.shape
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(50, 50))
    if len(faces) > 0:
        # pick largest face
        x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])
        cx, cy = x + fw / 2.0, y + fh / 2.0
        side = max(fw, fh) * margin_scale
        
        nx1 = max(0, int(cx - side / 2))
        ny1 = max(0, int(cy - side / 2))
        nx2 = min(w, int(cx + side / 2))
        ny2 = min(h, int(cy + side / 2))
        
        crop = frame_bgr[ny1:ny2, nx1:nx2]
        if crop.size > 0:
            return cv2.resize(crop, (target_size, target_size))

    # Center crop fallback
    m = min(h, w)
    top, left = (h - m) // 2, (w - m) // 2
    return cv2.resize(frame_bgr[top:top+m, left:left+m], (target_size, target_size))


def output_stem(task: dict) -> str:
    """Unique output basename for a video task: manipulation type + source
    stem. FaceForensics++ manipulated videos reuse the SAME filename (source
    pair id) across all 5 manipulation-type folders (e.g. 'Deepfakes/000_003.mp4'
    and 'Face2Face/000_003.mp4' are different content, same name), and the
    'original' videos use bare source ids ('003.mp4') which never collide with
    manipulated ones. Prefixing with manipulation type is therefore necessary
    and sufficient to make every output path unique -- without it, every
    manipulation variant of a given source pair overwrote the previous one on
    disk (confirmed: 5x more manifest rows than physical files existed).
    """
    stem = Path(task["path"]).stem
    return f"{task['manipulation']}__{stem}"


def process_single_video(task: dict, out_path: Path, frames_per_video: int, cascade_path: str) -> List[dict]:
    cascade = cv2.CascadeClassifier(cascade_path)
    vid_path = task["path"]
    split = task["split"]
    label = task["label"]
    out_stem = output_stem(task)

    save_subfolder = out_path / split / label
    save_subfolder.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(vid_path)
    if not cap.isOpened():
        return []
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        return []

    frame_indices = np.linspace(0, total_frames - 1, min(frames_per_video, total_frames), dtype=int)
    records = []

    for f_idx, idx in enumerate(frame_indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret and frame is not None:
            crop = detect_and_crop_face(frame, cascade, target_size=299, margin_scale=1.25)
            img_name = f"{out_stem}_f{f_idx:02d}.jpg"
            img_save_path = save_subfolder / img_name
            if img_save_path.exists():
                raise RuntimeError(
                    f"Output collision detected: {img_save_path} already exists "
                    f"(task manipulation={task['manipulation']!r}, source video={vid_path!r}). "
                    "Refusing to silently overwrite -- this is the exact bug that "
                    "corrupted the previous dataset."
                )
            cv2.imwrite(str(img_save_path), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])

            records.append({
                "image_path": str(img_save_path),
                "label": label,
                "numeric_label": task["numeric_label"],
                "source_id": task["source_id"],
                "manipulation": task["manipulation"],
                "split": split,
                "video_path": vid_path
            })

    cap.release()
    return records


def validate_no_collisions(video_tasks: List[dict], frames_per_video: int) -> None:
    """Pre-flight check: predict every output path (without touching disk) and
    fail loudly if any two tasks would produce the same path. Run this BEFORE
    processing the full dataset -- see PHASE 3 of the dataset-correction plan.
    """
    seen = {}
    collisions = []
    for task in video_tasks:
        out_stem = output_stem(task)
        key_base = (task["split"], task["label"], out_stem)
        for f_idx in range(frames_per_video):
            key = f"{key_base}_f{f_idx:02d}.jpg"
            if key in seen:
                collisions.append((key, seen[key], task["path"]))
            else:
                seen[key] = task["path"]
    if collisions:
        sample = "\n".join(f"  {k}: {a!r} vs {b!r}" for k, a, b in collisions[:10])
        raise RuntimeError(
            f"Output collision validation FAILED: {len(collisions)} colliding output "
            f"path(s) predicted before any processing began. Sample:\n{sample}"
        )
    logger.info("Collision validation passed: %d tasks x up to %d frames -> %d unique predicted output paths, 0 collisions.",
                len(video_tasks), frames_per_video, len(seen))


def process_dataset(
    dataset_root: str,
    output_dir: str,
    frames_per_video: int = 8,
    max_videos_per_class: int = None,
    manipulation_types: List[str] = None,
    num_workers: int = 8
):
    dataset_path = Path(dataset_root)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if manipulation_types is None:
        manipulation_types = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures", "FaceShifter"]

    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    video_tasks = []
    
    # Real videos
    real_dir = dataset_path / "original"
    if real_dir.exists():
        vids = sorted(real_dir.glob("*.mp4"))
        if max_videos_per_class:
            vids = vids[:max_videos_per_class]
        for vid in vids:
            sid = get_source_id(vid.name)
            if sid is not None:
                video_tasks.append({
                    "path": str(vid),
                    "filename": vid.name,
                    "label": "real",
                    "numeric_label": 0,
                    "manipulation": "original",
                    "source_id": sid,
                    "split": get_split(sid)
                })

    # Fake videos
    for manip in manipulation_types:
        fake_dir = dataset_path / manip
        if fake_dir.exists():
            vids = sorted(fake_dir.glob("*.mp4"))
            if max_videos_per_class:
                vids = vids[:max_videos_per_class]
            for vid in vids:
                sid = get_source_id(vid.name)
                if sid is not None:
                    video_tasks.append({
                        "path": str(vid),
                        "filename": vid.name,
                        "label": "fake",
                        "numeric_label": 1,
                        "manipulation": manip,
                        "source_id": sid,
                        "split": get_split(sid)
                    })

    logger.info("Found %d total videos to process with %d workers", len(video_tasks), num_workers)

    validate_no_collisions(video_tasks, frames_per_video)

    all_records = []
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = {
            executor.submit(process_single_video, task, out_path, frames_per_video, cascade_path): task
            for task in video_tasks
        }
        
        for i, future in enumerate(as_completed(futures)):
            res = future.result()
            all_records.extend(res)
            if (i + 1) % 100 == 0 or (i + 1) == len(futures):
                logger.info("Processed [%d/%d] videos. Extracted %d face crops.", i + 1, len(futures), len(all_records))

    # Export manifests
    df = pd.DataFrame(all_records)
    df.to_csv(out_path / "all_manifest.csv", index=False)
    
    for split_name in ["train", "val", "test"]:
        split_df = df[df["split"] == split_name]
        split_df[["image_path", "label"]].rename(columns={"image_path": "path"}).to_csv(
            out_path / f"manifest_{split_name}.csv", index=False
        )
        logger.info("Exported manifest_%s.csv: %d samples (%d real, %d fake)",
                    split_name, len(split_df),
                    len(split_df[split_df['label'] == 'real']),
                    len(split_df[split_df['label'] == 'fake']))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Parallel FaceForensics++ C23 Face Extraction")
    parser.add_argument("--dataset", type=str, required=True, help="Path to FaceForensics++_C23 root")
    parser.add_argument("--out", type=str, default="data/processed_ffpp", help="Output directory")
    parser.add_argument("--frames", type=int, default=8, help="Frames to extract per video")
    parser.add_argument("--limit", type=int, default=None, help="Max videos per category (for fast tests)")
    parser.add_argument("--workers", type=int, default=8, help="Parallel worker threads")
    args = parser.parse_args()

    process_dataset(
        dataset_root=args.dataset,
        output_dir=args.out,
        frames_per_video=args.frames,
        max_videos_per_class=args.limit,
        num_workers=args.workers
    )
