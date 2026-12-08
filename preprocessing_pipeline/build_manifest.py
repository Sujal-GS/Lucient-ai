"""Phase 3E: Dataset Manifest Generation & Split Integrity Module.

Builds structured CSV manifests for CNN training with rigorous split isolation,
verifying that no video or identity leaks across train/val/test partitions.
"""

import os
import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Set, Tuple
import pandas as pd

logger = logging.getLogger("preprocessing_pipeline.build_manifest")

MANIFEST_COLUMNS = [
    "image_path",
    "label",
    "video_id",
    "frame_number",
    "identity_id",
    "manipulation",
    "split",
    "source_video",
    "detector_confidence",
    "num_faces_detected",
    "crop_bbox"
]


class ManifestBuilder:
    """Manages metadata collection, partition validation, and manifest file serialization."""

    def __init__(self, output_dir: Path):
        self.output_dir = Path(output_dir)
        self.records: List[Dict[str, Any]] = []
        self._seen_paths: Set[str] = set()

    def add_record(
        self,
        image_path: str,
        label: int,
        video_id: str,
        frame_number: int,
        identity_id: int,
        manipulation: str,
        split: str,
        source_video: str,
        detector_confidence: float,
        num_faces_detected: int,
        crop_bbox: List[int]
    ) -> None:
        """Adds a single verified image crop record to the manifest."""
        norm_path = str(image_path).replace("\\", "/")
        if norm_path in self._seen_paths:
            raise ValueError(f"Duplicate image path detected in manifest: {norm_path}")

        self._seen_paths.add(norm_path)
        self.records.append({
            "image_path": norm_path,
            "label": int(label),
            "video_id": str(video_id),
            "frame_number": int(frame_number),
            "identity_id": int(identity_id),
            "manipulation": str(manipulation),
            "split": str(split).lower(),
            "source_video": str(source_video),
            "detector_confidence": round(float(detector_confidence), 6),
            "num_faces_detected": int(num_faces_detected),
            "crop_bbox": json.dumps(crop_bbox) if isinstance(crop_bbox, (list, tuple)) else str(crop_bbox)
        })

    def validate_split_integrity(self) -> Tuple[bool, List[str]]:
        """Verifies zero video or identity contamination across train, val, and test splits."""
        if not self.records:
            return True, ["No records to validate."]

        df = pd.DataFrame(self.records)
        errors = []

        # 1. Video-level split isolation
        video_split_groups = df.groupby("video_id")["split"].nunique()
        multi_split_videos = video_split_groups[video_split_groups > 1]
        if not multi_split_videos.empty:
            for vid, count in multi_split_videos.items():
                errors.append(f"LEAKAGE DETECTED: Video {vid} appears across {count} different splits!")

        # 2. Identity-level split isolation
        identity_split_groups = df.groupby("identity_id")["split"].nunique()
        multi_split_identities = identity_split_groups[identity_split_groups > 1]
        if not multi_split_identities.empty:
            for iid, count in multi_split_identities.items():
                errors.append(f"IDENTITY LEAKAGE DETECTED: Identity ID {iid} appears across {count} different splits!")

        # 3. Label validity check
        invalid_labels = df[~df["label"].isin([0, 1])]
        if not invalid_labels.empty:
            errors.append(f"INVALID LABELS DETECTED: Found {len(invalid_labels)} rows with non-binary labels.")

        is_valid = len(errors) == 0
        return is_valid, errors

    def save_manifests(self) -> Dict[str, Path]:
        """Saves master manifest.csv and individual per-split manifests (train/val/test)."""
        if not self.records:
            logger.warning("No records to write to manifest.")
            return {}

        self.output_dir.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame(self.records)
        df = df[MANIFEST_COLUMNS]

        # Save Master Manifest
        master_csv_path = self.output_dir / "manifest.csv"
        df.to_csv(master_csv_path, index=False)
        logger.info("Saved master manifest (%d rows) -> %s", len(df), master_csv_path)

        saved_paths = {"master": master_csv_path}

        # Save Per-Split Manifests
        for split_name in ["train", "val", "test"]:
            split_df = df[df["split"] == split_name]
            split_csv_path = self.output_dir / f"{split_name}_manifest.csv"
            split_df.to_csv(split_csv_path, index=False)
            saved_paths[split_name] = split_csv_path
            logger.info("Saved %s manifest (%d rows) -> %s", split_name, len(split_df), split_csv_path)

        return saved_paths

    def get_summary_statistics(self) -> Dict[str, Any]:
        """Computes summary statistics on class distribution and partitions."""
        if not self.records:
            return {"total_samples": 0}

        df = pd.DataFrame(self.records)
        summary = {
            "total_samples": len(df),
            "total_videos": int(df["video_id"].nunique()),
            "total_identities": int(df["identity_id"].nunique()),
            "splits": {},
            "manipulations": df["manipulation"].value_counts().to_dict(),
            "labels": {
                "real_0": int((df["label"] == 0).sum()),
                "fake_1": int((df["label"] == 1).sum())
            }
        }

        for split in df["split"].unique():
            split_df = df[df["split"] == split]
            summary["splits"][split] = {
                "total": len(split_df),
                "real": int((split_df["label"] == 0).sum()),
                "fake": int((split_df["label"] == 1).sum()),
                "videos": int(split_df["video_id"].nunique()),
                "identities": int(split_df["identity_id"].nunique())
            }

        return summary
