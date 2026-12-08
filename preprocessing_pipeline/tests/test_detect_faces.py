"""Unit Tests for Face Detection & Primary Face Selection Engine."""

import pytest
import numpy as np
from unittest.mock import MagicMock, patch
from preprocessing_pipeline.config import PreprocessingConfig
from preprocessing_pipeline.detect_faces import FaceDetector, DetectedFace, FrameDetectionResult


def test_detector_initialization_auto_and_haar():
    """Verify detector initialization and strict failure policies."""
    # Test explicit Haar initialization
    cfg_haar = PreprocessingConfig(detector_type="haar")
    detector_haar = FaceDetector(cfg_haar)
    assert detector_haar.backend_name == "haar_cpu"

    # Test auto initialization (should succeed on GPU)
    cfg_auto = PreprocessingConfig(detector_type="auto")
    detector_auto = FaceDetector(cfg_auto)
    assert "mtcnn" in detector_auto.backend_name

    # Test auto initialization failure when CUDA is missing (strict no silent fallback)
    with patch("torch.cuda.is_available", return_value=False):
        with pytest.raises(RuntimeError, match="detector_type='auto' requires an available CUDA device"):
            FaceDetector(cfg_auto)


def test_confidence_filtering():
    """Verify that bounding boxes below min_face_confidence are strictly filtered out."""
    cfg = PreprocessingConfig(detector_type="haar", min_face_confidence=0.85)
    detector = FaceDetector(cfg)

    # Mock _detect_mtcnn returning one high-conf and one low-conf box
    raw_boxes = np.array([[10, 10, 100, 100], [120, 120, 200, 200]], dtype=np.float32)
    raw_scores = np.array([0.95, 0.60], dtype=np.float32)

    detector.backend_name = "mtcnn_gpu"
    with patch.object(detector, "_detect_mtcnn", return_value=(raw_boxes, raw_scores)):
        dummy_frame = np.zeros((300, 300, 3), dtype=np.uint8)
        res = detector.detect_faces(dummy_frame)

        assert res.success is True
        assert res.num_faces_detected == 1
        assert len(res.all_faces) == 1
        assert res.all_faces[0].confidence == pytest.approx(0.95, rel=1e-3)
        assert res.primary_bbox == (10, 10, 100, 100)


def test_multiple_face_preservation_and_primary_selection():
    """Verify all faces are preserved in metadata while the largest is deterministically primary."""
    cfg = PreprocessingConfig(detector_type="haar", min_face_confidence=0.80)
    detector = FaceDetector(cfg)
    detector.backend_name = "mtcnn_gpu"

    # Box 1: 50x50 = 2500 area, conf 0.99
    # Box 2: 100x100 = 10000 area, conf 0.92 (Larger foreground face)
    # Box 3: 60x60 = 3600 area, conf 0.85
    raw_boxes = np.array([
        [10, 10, 60, 60],
        [50, 50, 150, 150],
        [160, 160, 220, 220]
    ], dtype=np.float32)
    raw_scores = np.array([0.99, 0.92, 0.85], dtype=np.float32)

    with patch.object(detector, "_detect_mtcnn", return_value=(raw_boxes, raw_scores)):
        dummy_frame = np.zeros((400, 400, 3), dtype=np.uint8)
        res = detector.detect_faces(dummy_frame, metadata={"video_id": "001", "frame": 5})

        assert res.success is True
        assert res.num_faces_detected == 3
        assert len(res.all_faces) == 3
        # Metadata preserved
        assert res.metadata["video_id"] == "001"
        assert res.metadata["frame"] == 5

        # Primary face must be the largest area (Box 2)
        assert res.primary_bbox == (50, 50, 150, 150)
        assert res.primary_confidence == pytest.approx(0.92, rel=1e-3)
        assert res.all_faces[0].is_primary is True
        assert res.all_faces[1].is_primary is False
        assert res.all_faces[2].is_primary is False


def test_no_face_frame_handling():
    """Verify that frames with no detected face return safe results without error or fabrication."""
    cfg = PreprocessingConfig(detector_type="haar")
    detector = FaceDetector(cfg)
    detector.backend_name = "mtcnn_gpu"

    with patch.object(detector, "_detect_mtcnn", return_value=(None, None)):
        dummy_frame = np.zeros((300, 300, 3), dtype=np.uint8)
        res = detector.detect_faces(dummy_frame)

        assert res.success is False
        assert res.num_faces_detected == 0
        assert res.primary_bbox is None
        assert res.primary_confidence is None
        assert len(res.all_faces) == 0


def test_invalid_and_out_of_bounds_bounding_boxes():
    """Verify coordinate clamping and rejection of degenerate/inverted bounding boxes."""
    cfg = PreprocessingConfig(detector_type="haar", min_face_confidence=0.50, min_face_size=(20, 20))
    detector = FaceDetector(cfg)
    detector.backend_name = "mtcnn_gpu"

    # Box 1: Extends beyond boundaries [-20, -20, 350, 350] -> should clamp to [0, 0, 300, 300]
    # Box 2: Inverted / degenerate [50, 50, 40, 40] -> should be rejected
    # Box 3: Smaller than min_size [10, 10, 15, 15] -> should be rejected
    raw_boxes = np.array([
        [-20, -20, 350, 350],
        [50, 50, 40, 40],
        [10, 10, 15, 15]
    ], dtype=np.float32)
    raw_scores = np.array([0.98, 0.95, 0.90], dtype=np.float32)

    with patch.object(detector, "_detect_mtcnn", return_value=(raw_boxes, raw_scores)):
        dummy_frame = np.zeros((300, 300, 3), dtype=np.uint8)
        res = detector.detect_faces(dummy_frame)

        assert res.success is True
        assert res.num_faces_detected == 1
        assert res.primary_bbox == (0, 0, 300, 300)


def test_deterministic_primary_face_selection():
    """Verify that multiple consecutive calls on identical detections produce identical results."""
    cfg = PreprocessingConfig(detector_type="haar", min_face_confidence=0.80)
    detector = FaceDetector(cfg)
    detector.backend_name = "mtcnn_gpu"

    raw_boxes = np.array([
        [10, 10, 100, 100],
        [100, 100, 200, 200]
    ], dtype=np.float32)
    raw_scores = np.array([0.91, 0.91], dtype=np.float32)

    with patch.object(detector, "_detect_mtcnn", return_value=(raw_boxes, raw_scores)):
        dummy_frame = np.zeros((300, 300, 3), dtype=np.uint8)
        res1 = detector.detect_faces(dummy_frame)
        res2 = detector.detect_faces(dummy_frame)

        assert res1.primary_bbox == res2.primary_bbox
        assert res1.primary_confidence == res2.primary_confidence
        assert [f.to_dict() for f in res1.all_faces] == [f.to_dict() for f in res2.all_faces]
