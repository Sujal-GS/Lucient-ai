"""Unit Tests for Phase 3B: Frame Extraction & Sampling."""

import pytest
import numpy as np
from pathlib import Path
import tempfile
import cv2

from preprocessing_pipeline.config import PreprocessingConfig
from preprocessing_pipeline.extract_frames import (
    get_uniform_frame_indices,
    generate_collision_safe_stem,
    extract_frames_from_video,
    save_raw_frames
)

def test_uniform_frame_indices_standard():
    # 300 frames total, request 8 samples
    indices = get_uniform_frame_indices(300, 8)
    assert len(indices) == 8
    assert indices[0] == 0
    assert indices[-1] == 299
    # Ensure monotonically strictly increasing
    assert np.all(np.diff(indices) > 0)

def test_uniform_frame_indices_edge_cases():
    # Empty video
    assert len(get_uniform_frame_indices(0, 8)) == 0
    # Single frame video
    assert list(get_uniform_frame_indices(1, 8)) == [0]
    # Request more samples than total frames
    assert list(get_uniform_frame_indices(4, 10)) == [0, 1, 2, 3]

def test_collision_safe_stem_generation():
    stem1 = generate_collision_safe_stem("dataset/Deepfakes/000_003.mp4", "Deepfakes")
    stem2 = generate_collision_safe_stem("dataset/FaceSwap/000_003.mp4", "FaceSwap")
    stem3 = generate_collision_safe_stem("dataset/original/000.mp4", "original")

    assert stem1 == "Deepfakes_000_003"
    assert stem2 == "FaceSwap_000_003"
    assert stem3 == "real_000"
    # Guaranteed distinct!
    assert stem1 != stem2

def test_extract_frames_on_sample_video():
    config = PreprocessingConfig(frames_per_video=8)
    sample_video = Path(r"c:\CORE\Hack\PES\LUCIENT_AI\dataset\FaceForensics ++ (C23)\FaceForensics++_C23\original\000.mp4")
    
    if not sample_video.exists():
        pytest.skip(f"Sample video not found at {sample_video}")

    frames, meta = extract_frames_from_video(sample_video, num_frames=config.frames_per_video)
    
    assert meta["is_readable"] is True
    assert meta["width"] > 0
    assert meta["height"] > 0
    assert len(frames) == 8

    # Check each frame tuple
    for f_idx, frame_arr in frames:
        assert isinstance(f_idx, int)
        assert isinstance(frame_arr, np.ndarray)
        assert frame_arr.shape == (meta["height"], meta["width"], 3)

    # Test saving to temporary directory
    with tempfile.TemporaryDirectory() as tmp_dir:
        stem = generate_collision_safe_stem(sample_video, "original")
        records = save_raw_frames(frames, Path(tmp_dir), stem)
        assert len(records) == 8
        for rec in records:
            assert Path(rec["image_path"]).exists()
            assert rec["width"] == meta["width"]
            assert rec["height"] == meta["height"]
