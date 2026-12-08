"""Phase 3D: Deterministic Face Cropping & 224x224 Spatial Normalization Module.

Takes detected primary face bounding boxes, applies context margin expansion (1.25x),
enforces a 1:1 square aspect ratio without stretching, clamps safely to frame boundaries,
and standardizes outputs to 224x224 RGB numpy arrays ready for CNN consumption.
"""

import logging
from dataclasses import dataclass, field
from typing import Tuple, Optional, Dict, Any, Union
import numpy as np
import cv2

from preprocessing_pipeline.config import PreprocessingConfig
from preprocessing_pipeline.detect_faces import FrameDetectionResult

logger = logging.getLogger("preprocessing_pipeline.crop_faces")


@dataclass
class CroppedFaceResult:
    """Encapsulates the complete result of face cropping and spatial formatting."""
    success: bool
    image_rgb: Optional[np.ndarray] = None  # Exactly (224, 224, 3) uint8 RGB array
    original_bbox: Optional[Tuple[int, int, int, int]] = None
    final_crop_bbox: Optional[Tuple[int, int, int, int]] = None
    original_frame_size: Optional[Tuple[int, int]] = None  # (width, height)
    crop_size_before_resize: Optional[Tuple[int, int]] = None  # (crop_w, crop_h)
    final_size: Tuple[int, int] = (224, 224)
    detector_confidence: Optional[float] = None
    error_message: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Converts crop result metadata to serializable dict (excluding heavy raw array)."""
        return {
            "success": self.success,
            "original_bbox": list(self.original_bbox) if self.original_bbox else None,
            "final_crop_bbox": list(self.final_crop_bbox) if self.final_crop_bbox else None,
            "original_frame_size": list(self.original_frame_size) if self.original_frame_size else None,
            "crop_size_before_resize": list(self.crop_size_before_resize) if self.crop_size_before_resize else None,
            "final_size": list(self.final_size),
            "detector_confidence": self.detector_confidence,
            "error_message": self.error_message,
            "metadata": self.metadata
        }


def compute_square_crop_bbox(
    bbox: Tuple[int, int, int, int],
    frame_width: int,
    frame_height: int,
    margin_scale: float = 1.25
) -> Optional[Tuple[int, int, int, int]]:
    """Calculates a centered, expanded square crop bounding box with boundary clamping.

    Geometry Steps:
    1. Compute raw width (w) and height (h) of the detected box.
    2. Compute face center coordinates (cx, cy).
    3. Compute square side length: side = max(w, h) * margin_scale.
    4. Construct centered square coordinates around (cx, cy).
    5. If the square extends past image boundaries, shift it back into frame if possible.
    6. Strictly clamp to [0, frame_width] and [0, frame_height].

    Args:
        bbox: (x1, y1, x2, y2) detected box.
        frame_width: Width of the source frame.
        frame_height: Height of the source frame.
        margin_scale: Expansion scale factor (default: 1.25).

    Returns:
        Clamped square bounding box (x1, y1, x2, y2), or None if input bbox is invalid.
    """
    if bbox is None or len(bbox) != 4:
        return None

    x1, y1, x2, y2 = bbox
    raw_w = x2 - x1
    raw_h = y2 - y1

    # Validate raw bounding box
    if raw_w <= 0 or raw_h <= 0 or frame_width <= 0 or frame_height <= 0:
        return None

    # Face center
    cx = x1 + raw_w / 2.0
    cy = y1 + raw_h / 2.0

    # Expand context margin and compute exact integer square side
    side = max(raw_w, raw_h) * margin_scale
    final_side = max(1, int(round(side)))

    # Initial centered integer coordinates
    final_x1 = int(round(cx - final_side / 2.0))
    final_y1 = int(round(cy - final_side / 2.0))
    final_x2 = final_x1 + final_side
    final_y2 = final_y1 + final_side

    # Smart frame shift to preserve full square area without truncation when near edges
    if final_side <= frame_width:
        if final_x1 < 0:
            final_x2 += -final_x1
            final_x1 = 0
        elif final_x2 > frame_width:
            final_x1 -= (final_x2 - frame_width)
            final_x2 = frame_width

    if final_side <= frame_height:
        if final_y1 < 0:
            final_y2 += -final_y1
            final_y1 = 0
        elif final_y2 > frame_height:
            final_y1 -= (final_y2 - frame_height)
            final_y2 = frame_height

    # Strict boundary clamping as final safety floor
    final_x1 = max(0, min(final_x1, frame_width - 1))
    final_y1 = max(0, min(final_y1, frame_height - 1))
    final_x2 = max(final_x1 + 1, min(final_x2, frame_width))
    final_y2 = max(final_y1 + 1, min(final_y2, frame_height))

    if (final_x2 - final_x1) <= 0 or (final_y2 - final_y1) <= 0:
        return None

    return (final_x1, final_y1, final_x2, final_y2)


class FaceCropper:
    """Production-grade face cropper and 224x224 RGB image normalizer."""

    def __init__(self, config: Optional[PreprocessingConfig] = None):
        self.config = config or PreprocessingConfig()
        self.target_size = self.config.target_size  # (224, 224)
        self.margin_scale = self.config.margin_scale  # 1.25

    def crop_and_normalize(
        self,
        frame: np.ndarray,
        detection_result: Union[FrameDetectionResult, Dict[str, Any]],
        is_bgr: bool = False
    ) -> CroppedFaceResult:
        """Crops the primary detected face, resizes to 224x224, and ensures RGB output.

        Args:
            frame: Input frame image as numpy uint8 array.
            detection_result: FrameDetectionResult or dict containing primary face info.
            is_bgr: Set to True if input frame is BGR (from cv2.imread / cv2.VideoCapture).

        Returns:
            CroppedFaceResult with validated 224x224 RGB image and metadata.
        """
        # Parse detection input
        if isinstance(detection_result, FrameDetectionResult):
            success = detection_result.success
            primary_bbox = detection_result.primary_bbox
            confidence = detection_result.primary_confidence
            metadata = dict(detection_result.metadata)
        elif isinstance(detection_result, dict):
            success = detection_result.get("success", False)
            primary_bbox = detection_result.get("primary_bbox")
            if primary_bbox:
                primary_bbox = tuple(primary_bbox)
            confidence = detection_result.get("primary_confidence")
            metadata = dict(detection_result.get("metadata", {}))
        else:
            return CroppedFaceResult(
                success=False,
                error_message=f"Unsupported detection_result type: {type(detection_result)}"
            )

        # 1. Handle No-Face Detection Safely
        if not success or primary_bbox is None:
            return CroppedFaceResult(
                success=False,
                original_bbox=None,
                final_crop_bbox=None,
                detector_confidence=confidence,
                error_message="No primary face detected in frame. Frame rejected safely.",
                metadata=metadata
            )

        # 2. Validate Frame Array
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            return CroppedFaceResult(
                success=False,
                error_message="Input frame array is invalid, None, or empty.",
                metadata=metadata
            )

        if len(frame.shape) != 3 or frame.shape[2] != 3:
            return CroppedFaceResult(
                success=False,
                error_message=f"Expected 3-channel image, got shape {frame.shape}.",
                metadata=metadata
            )

        frame_h, frame_w = frame.shape[:2]
        frame_size = (frame_w, frame_h)

        # 3. Compute Square Crop Coordinates with 1.25 Margin
        crop_bbox = compute_square_crop_bbox(
            bbox=primary_bbox,
            frame_width=frame_w,
            frame_height=frame_h,
            margin_scale=self.margin_scale
        )

        if crop_bbox is None:
            return CroppedFaceResult(
                success=False,
                original_bbox=primary_bbox,
                original_frame_size=frame_size,
                detector_confidence=confidence,
                error_message="Failed to compute valid square bounding box.",
                metadata=metadata
            )

        cx1, cy1, cx2, cy2 = crop_bbox
        crop_w = cx2 - cx1
        crop_h = cy2 - cy1

        # 4. Extract Face Crop Slice
        face_crop = frame[cy1:cy2, cx1:cx2].copy()
        if face_crop.size == 0 or face_crop.shape[0] == 0 or face_crop.shape[1] == 0:
            return CroppedFaceResult(
                success=False,
                original_bbox=primary_bbox,
                final_crop_bbox=crop_bbox,
                original_frame_size=frame_size,
                detector_confidence=confidence,
                error_message="Extracted face crop slice was empty.",
                metadata=metadata
            )

        # 5. Convert Color Space to RGB if BGR
        if is_bgr:
            face_crop_rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
        else:
            face_crop_rgb = face_crop

        # 6. High-Quality Resize to Exactly 224x224
        # Use INTER_AREA for downsampling (anti-aliasing) and INTER_CUBIC for upsampling
        if crop_w >= self.target_size[0] and crop_h >= self.target_size[1]:
            interp = cv2.INTER_AREA
        else:
            interp = cv2.INTER_CUBIC

        resized_rgb = cv2.resize(face_crop_rgb, self.target_size, interpolation=interp)

        # 7. Deep Image Validation (Physical checks)
        if (
            resized_rgb is None
            or resized_rgb.shape != (self.target_size[1], self.target_size[0], 3)
            or resized_rgb.dtype != np.uint8
            or resized_rgb.size == 0
        ):
            return CroppedFaceResult(
                success=False,
                original_bbox=primary_bbox,
                final_crop_bbox=crop_bbox,
                original_frame_size=frame_size,
                crop_size_before_resize=(crop_w, crop_h),
                detector_confidence=confidence,
                error_message="Failed post-resize validation check.",
                metadata=metadata
            )

        return CroppedFaceResult(
            success=True,
            image_rgb=resized_rgb,
            original_bbox=primary_bbox,
            final_crop_bbox=crop_bbox,
            original_frame_size=frame_size,
            crop_size_before_resize=(crop_w, crop_h),
            final_size=self.target_size,
            detector_confidence=confidence,
            metadata=metadata
        )
