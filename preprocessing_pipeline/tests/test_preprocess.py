"""Unit Tests for Master Preprocessing Pipeline & Manifest Builder."""

import pytest
import numpy as np
import pandas as pd
from pathlib import Path
from unittest.mock import MagicMock, patch

from preprocessing_pipeline.config import PreprocessingConfig
from preprocessing_pipeline.build_manifest import ManifestBuilder, MANIFEST_COLUMNS
from preprocessing_pipeline.preprocess import PreprocessingPipeline


def test_manifest_builder_add_and_duplicate_detection(tmp_path):
    """Test adding records to manifest and catching duplicate paths."""
    builder = ManifestBuilder(tmp_path)

    builder.add_record(
        image_path="train/real/original_000_f000.jpg",
        label=0,
        video_id="000",
        frame_number=0,
        identity_id=0,
        manipulation="original",
        split="train",
        source_video="original_000",
        detector_confidence=0.999,
        num_faces_detected=1,
        crop_bbox=[10, 10, 100, 100]
    )
    assert len(builder.records) == 1

    # Attempt adding duplicate path -> should raise ValueError
    with pytest.raises(ValueError, match="Duplicate image path detected"):
        builder.add_record(
            image_path="train/real/original_000_f000.jpg",
            label=0,
            video_id="000",
            frame_number=1,
            identity_id=0,
            manipulation="original",
            split="train",
            source_video="original_000",
            detector_confidence=0.999,
            num_faces_detected=1,
            crop_bbox=[10, 10, 100, 100]
        )


def test_manifest_split_leakage_detection(tmp_path):
    """Test that split integrity catches both video and identity leakage."""
    builder = ManifestBuilder(tmp_path)

    # Valid non-leaking records
    builder.add_record(
        image_path="train/real/000_f0.jpg", label=0, video_id="000",
        frame_number=0, identity_id=0, manipulation="original",
        split="train", source_video="000", detector_confidence=0.99,
        num_faces_detected=1, crop_bbox=[0, 0, 10, 10]
    )
    builder.add_record(
        image_path="val/real/750_f0.jpg", label=0, video_id="750",
        frame_number=0, identity_id=750, manipulation="original",
        split="val", source_video="750", detector_confidence=0.99,
        num_faces_detected=1, crop_bbox=[0, 0, 10, 10]
    )

    is_valid, errors = builder.validate_split_integrity()
    assert is_valid is True
    assert len(errors) == 0

    # Inject video leakage (same video in val split)
    builder.add_record(
        image_path="val/fake/000_f1.jpg", label=1, video_id="000",
        frame_number=1, identity_id=0, manipulation="Deepfakes",
        split="val", source_video="000", detector_confidence=0.99,
        num_faces_detected=1, crop_bbox=[0, 0, 10, 10]
    )
    is_valid, errors = builder.validate_split_integrity()
    assert is_valid is False
    assert any("LEAKAGE DETECTED" in err for err in errors)


def test_manifest_saving_and_column_format(tmp_path):
    """Test that CSV manifests are written with the exact schema and correct split rows."""
    builder = ManifestBuilder(tmp_path)

    for i in range(10):
        split = "train" if i < 6 else ("val" if i < 8 else "test")
        builder.add_record(
            image_path=f"{split}/real/img_{i}.jpg",
            label=0,
            video_id=f"{i:03d}",
            frame_number=i,
            identity_id=i,
            manipulation="original",
            split=split,
            source_video=f"{i:03d}",
            detector_confidence=0.99,
            num_faces_detected=1,
            crop_bbox=[0, 0, 50, 50]
        )

    saved = builder.save_manifests()
    assert "master" in saved
    assert "train" in saved
    assert "val" in saved
    assert "test" in saved

    master_df = pd.read_csv(saved["master"])
    assert len(master_df) == 10
    assert list(master_df.columns) == MANIFEST_COLUMNS
    assert len(pd.read_csv(saved["train"])) == 6
    assert len(pd.read_csv(saved["val"])) == 2
    assert len(pd.read_csv(saved["test"])) == 2


def test_pipeline_video_discovery(tmp_path):
    """Test discovering and partitioning raw videos from dataset directory."""
    # Create mock dataset directory
    orig_dir = tmp_path / "original"
    df_dir = tmp_path / "Deepfakes"
    orig_dir.mkdir()
    df_dir.mkdir()

    # Touch mock mp4 files
    (orig_dir / "000.mp4").touch()
    (orig_dir / "750.mp4").touch()
    (df_dir / "000_003.mp4").touch()

    cfg = PreprocessingConfig(dataset_root=tmp_path, detector_type="haar")
    pipeline = PreprocessingPipeline(cfg)
    catalog = pipeline.discover_raw_videos()

    assert len(catalog) == 3
    # Check splits assigned accurately
    splits_dict = {c["video_id"]: c["split"] for c in catalog}
    assert splits_dict["000"] == "train"
    assert splits_dict["750"] == "val"
