"""
Person 2 Deliverable: scripts/build_manifest.py
Builds dataset manifest CSV guaranteeing strict video-level identity split separation to prevent data leakage.
"""

import os
import csv
import random
from typing import List, Dict, Any, Tuple

VALID_EXTENSIONS = ('.jpg', '.jpeg', '.png')

def split_dataset_by_video(
    video_map: Dict[str, List[str]],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42
) -> Dict[str, str]:
    """
    Assigns each unique video ID to a split (train/val/test).
    Guarantees 100% that all frames from the same video stay in the same split.
    """
    random.seed(seed)
    video_ids = sorted(list(video_map.keys()))
    random.shuffle(video_ids)

    n_total = len(video_ids)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)

    video_to_split = {}
    for i, vid in enumerate(video_ids):
        if i < n_train:
            video_to_split[vid] = "train"
        elif i < n_train + n_val:
            video_to_split[vid] = "val"
        else:
            video_to_split[vid] = "test"

    return video_to_split


def build_manifest(processed_dir: str, output_csv: str = "processed/manifest.csv") -> str:
    """
    Scans processed frame directory and generates manifest.csv.
    """
    records = []
    
    # Collect frames by video ID
    video_frames = {}
    
    if os.path.exists(processed_dir):
        for root, _, files in os.walk(processed_dir):
            for file in files:
                if file.lower().endswith(VALID_EXTENSIONS):
                    filepath = os.path.join(root, file)
                    rel_path = os.path.relpath(filepath, processed_dir)
                    
                    # Parse label (real vs fake) and video ID
                    parts = normpath_split(rel_path)
                    
                    label_str = "fake" if "fake" in rel_path.lower() else "real"
                    label = 1 if label_str == "fake" else 0
                    
                    # Extract stem for video grouping
                    video_id = parts[0] if len(parts) > 1 else file.split('_frame')[0]
                    manipulation = parts[1] if len(parts) > 2 else ("face_swap" if label == 1 else "authentic")
                    
                    if video_id not in video_frames:
                        video_frames[video_id] = []
                    
                    video_frames[video_id].append({
                        "filepath": filepath,
                        "rel_path": rel_path,
                        "video_id": video_id,
                        "label_str": label_str,
                        "label": label,
                        "manipulation": manipulation
                    })

    # Determine splits without leakage
    video_to_split = split_dataset_by_video(video_frames) if video_frames else {}

    os.makedirs(os.path.dirname(os.path.abspath(output_csv)), exist_ok=True)
    
    fieldnames = ["frame_path", "video_id", "label_str", "label", "split", "manipulation_type"]
    
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        
        for video_id, frames in video_frames.items():
            split = video_to_split.get(video_id, "train")
            for item in frames:
                writer.writerow({
                    "frame_path": item["filepath"],
                    "video_id": item["video_id"],
                    "label_str": item["label_str"],
                    "label": item["label"],
                    "split": split,
                    "manipulation_type": item["manipulation"]
                })

    print(f"[*] Manifest saved to {output_csv} with {sum(len(v) for v in video_frames.values())} total frames across {len(video_frames)} unique videos.")
    return output_csv


def normpath_split(path: str) -> List[str]:
    path = os.path.normpath(path)
    return path.split(os.sep)


if __name__ == "__main__":
    build_manifest("processed", "processed/manifest.csv")
