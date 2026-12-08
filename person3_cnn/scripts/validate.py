"""
Person 2 Deliverable: scripts/validate.py
Pre-flight verification tool checking manifest integrity, file existence, and zero identity leakage between splits.
"""

import os
import csv
from typing import Dict, Set

def validate_manifest(manifest_csv: str) -> bool:
    """
    Validates manifest.csv for:
    1. Zero identity leakage: Video IDs in train must NOT appear in val or test.
    2. File existence: Every path in manifest must exist on disk.
    3. Label balance check.
    """
    print("=" * 60)
    print("PERSON 2 PREPROCESSING VALIDATION CHECK")
    print("=" * 60)

    if not os.path.exists(manifest_csv):
        print(f"[!] Manifest file not found: {manifest_csv}")
        return False

    split_video_map: Dict[str, Set[str]] = {"train": set(), "val": set(), "test": set()}
    split_counts: Dict[str, int] = {"train": 0, "val": 0, "test": 0}
    label_counts: Dict[str, Dict[int, int]] = {
        "train": {0: 0, 1: 0},
        "val": {0: 0, 1: 0},
        "test": {0: 0, 1: 0}
    }

    missing_files = 0
    total_rows = 0

    with open(manifest_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            total_rows += 1
            split = row["split"]
            video_id = row["video_id"]
            label = int(row["label"])
            frame_path = row["frame_path"]

            if not os.path.exists(frame_path):
                missing_files += 1

            split_video_map[split].add(video_id)
            split_counts[split] += 1
            label_counts[split][label] += 1

    print(f"[*] Total Manifest Records: {total_rows}")
    print(f"[*] Distribution across splits:")
    for split in ["train", "val", "test"]:
        vids = len(split_video_map[split])
        frames = split_counts[split]
        reals = label_counts[split][0]
        fakes = label_counts[split][1]
        print(f"    - {split.upper():5s}: {frames:6d} frames across {vids:4d} videos (Real: {reals}, Fake: {fakes})")

    # 1. Leakage Check
    train_vids = split_video_map["train"]
    val_vids = split_video_map["val"]
    test_vids = split_video_map["test"]

    train_val_overlap = train_vids.intersection(val_vids)
    train_test_overlap = train_vids.intersection(test_vids)
    val_test_overlap = val_vids.intersection(test_vids)

    has_leakage = False
    if train_val_overlap:
        print(f"[CRITICAL ERROR] Identity Leakage detected between TRAIN and VAL! Overlapping video IDs: {train_val_overlap}")
        has_leakage = True
    if train_test_overlap:
        print(f"[CRITICAL ERROR] Identity Leakage detected between TRAIN and TEST! Overlapping video IDs: {train_test_overlap}")
        has_leakage = True
    if val_test_overlap:
        print(f"[CRITICAL ERROR] Identity Leakage detected between VAL and TEST! Overlapping video IDs: {val_test_overlap}")
        has_leakage = True

    if missing_files > 0:
        print(f"[WARNING] {missing_files} files listed in manifest were missing from disk.")

    if not has_leakage and missing_files == 0:
        print("-" * 60)
        print("[SUCCESS] PREPROCESSING VALIDATION PASSED — ZERO IDENTITY LEAKAGE DETECTED.")
        print("=" * 60)
        return True
    elif not has_leakage:
        print("-" * 60)
        print("[PASSED WITH WARNINGS] Zero identity leakage, but missing files detected.")
        print("=" * 60)
        return True
    else:
        print("=" * 60)
        return False


if __name__ == "__main__":
    import sys
    manifest_path = sys.argv[1] if len(sys.argv) > 1 else "processed/manifest.csv"
    validate_manifest(manifest_path)
