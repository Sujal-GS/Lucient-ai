"""Unit Tests for Phase 3D Face Cropper & Spatial 224x224 Formatting."""

import pytest
import numpy as np
import cv2
from preprocessing_pipeline.config import PreprocessingConfig
from preprocessing_pipeline.detect_faces import FrameDetectionResult
from preprocessing_pipeline.crop_faces import (
    FaceCropper,
    CroppedFaceResult,
    compute_square_crop_bbox
)


def test_square_crop_from_rectangular_bounding_box():
    """1. Test that rectangular bounding boxes produce 1:1 square crop boxes before resize."""
    # Rectangular box: width 100, height 60
    bbox = (200, 200, 300, 260)
    crop_box = compute_square_crop_bbox(bbox, frame_width=800, frame_height=800, margin_scale=1.25)
    assert crop_box is not None
    x1, y1, x2, y2 = crop_box
    w = x2 - x1
    h = y2 - y1
    assert w == h, f"Crop box must be square: w={w}, h={h}"


def test_margin_1_25_expansion():
    """2. Test that 1.25 margin expands the bounding box side to exactly max(w, h) * 1.25."""
    # Box: 100 x 80 -> max dimension = 100 -> side = 100 * 1.25 = 125
    bbox = (300, 300, 400, 380)
    crop_box = compute_square_crop_bbox(bbox, frame_width=1000, frame_height=1000, margin_scale=1.25)
    assert crop_box is not None
    x1, y1, x2, y2 = crop_box
    assert (x2 - x1) == 125
    assert (y2 - y1) == 125


def test_boundary_clamping_center():
    """3. Test that coordinates strictly stay within frame dimensions [0, frame_w] and [0, frame_h]."""
    bbox = (10, 10, 110, 110)
    crop_box = compute_square_crop_bbox(bbox, frame_width=500, frame_height=500, margin_scale=1.25)
    assert crop_box is not None
    x1, y1, x2, y2 = crop_box
    assert x1 >= 0 and y1 >= 0
    assert x2 <= 500 and y2 <= 500


def test_face_near_image_edge():
    """4. Test face touching the frame border is shifted safely without breaking square area."""
    # Face at top-left edge (0, 0, 100, 100) -> side = 125
    bbox = (0, 0, 100, 100)
    crop_box = compute_square_crop_bbox(bbox, frame_width=640, frame_height=480, margin_scale=1.25)
    assert crop_box is not None
    x1, y1, x2, y2 = crop_box
    assert x1 >= 0 and y1 >= 0
    assert (x2 - x1) == 125
    assert (y2 - y1) == 125


def test_very_small_face():
    """5. Test very small face bounding box (e.g. 20x20) upsamples cleanly to 224x224."""
    cropper = FaceCropper()
    dummy_frame = np.ones((500, 500, 3), dtype=np.uint8) * 128
    det_result = FrameDetectionResult(
        success=True,
        num_faces_detected=1,
        primary_bbox=(200, 200, 220, 220),
        primary_confidence=0.99
    )
    res = cropper.crop_and_normalize(dummy_frame, det_result)
    assert res.success is True
    assert res.image_rgb is not None
    assert res.image_rgb.shape == (224, 224, 3)
    assert res.final_size == (224, 224)


def test_invalid_bounding_box():
    """6. Test invalid or degenerate bounding boxes are safely rejected."""
    # Negative width box
    assert compute_square_crop_bbox((100, 100, 50, 200), 500, 500) is None
    # None bbox
    assert compute_square_crop_bbox(None, 500, 500) is None
    # Zero width box
    assert compute_square_crop_bbox((100, 100, 100, 200), 500, 500) is None


def test_no_face_input():
    """7. Test that frames with no face return a safe failure result with no fabrication."""
    cropper = FaceCropper()
    dummy_frame = np.zeros((500, 500, 3), dtype=np.uint8)
    det_result = FrameDetectionResult(
        success=False,
        num_faces_detected=0,
        primary_bbox=None,
        primary_confidence=None
    )
    res = cropper.crop_and_normalize(dummy_frame, det_result)
    assert res.success is False
    assert res.image_rgb is None
    assert res.original_bbox is None
    assert "No primary face" in res.error_message


def test_exact_224_output():
    """8. Test that output array is strictly shape (224, 224, 3) and uint8."""
    cropper = FaceCropper()
    dummy_frame = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)
    det_result = FrameDetectionResult(
        success=True,
        num_faces_detected=1,
        primary_bbox=(400, 200, 600, 450),
        primary_confidence=0.995
    )
    res = cropper.crop_and_normalize(dummy_frame, det_result)
    assert res.success is True
    assert res.image_rgb.shape == (224, 224, 3)
    assert res.image_rgb.dtype == np.uint8


def test_rgb_conversion():
    """9. Test that BGR inputs are properly converted to RGB."""
    cropper = FaceCropper()
    # Create pure blue frame in BGR: [255, 0, 0]
    bgr_frame = np.zeros((300, 300, 3), dtype=np.uint8)
    bgr_frame[:, :] = [255, 0, 0]  # Pure Blue in BGR

    det_result = FrameDetectionResult(
        success=True,
        num_faces_detected=1,
        primary_bbox=(50, 50, 150, 150),
        primary_confidence=0.98
    )
    res = cropper.crop_and_normalize(bgr_frame, det_result, is_bgr=True)
    assert res.success is True
    # In RGB, pure blue should be [0, 0, 255]
    assert res.image_rgb[0, 0, 0] == 0    # R
    assert res.image_rgb[0, 0, 1] == 0    # G
    assert res.image_rgb[0, 0, 2] == 255  # B


def test_deterministic_crop_coordinates():
    """10. Test that identical inputs generate bit-identical crop boxes and pixel outputs."""
    cropper = FaceCropper()
    dummy_frame = np.random.RandomState(42).randint(0, 255, (400, 400, 3), dtype=np.uint8)
    det_result = FrameDetectionResult(
        success=True,
        num_faces_detected=1,
        primary_bbox=(100, 100, 220, 240),
        primary_confidence=0.96
    )
    res1 = cropper.crop_and_normalize(dummy_frame, det_result)
    res2 = cropper.crop_and_normalize(dummy_frame, det_result)

    assert res1.final_crop_bbox == res2.final_crop_bbox
    assert res1.crop_size_before_resize == res2.crop_size_before_resize
    assert np.array_equal(res1.image_rgb, res2.image_rgb)
