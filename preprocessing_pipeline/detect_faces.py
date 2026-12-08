"""Face Detection & Primary Face Selection Engine.

Provides deterministic face detection using PyTorch-accelerated MTCNN
(or explicitly requested Haar cascades), extracting candidate bounding boxes,
confidence scores, and selecting the primary face for CNN classification.
"""

import logging
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict, Any
import numpy as np
import cv2

try:
    import torch
    from facenet_pytorch import MTCNN
    HAS_FACENET = True
except ImportError:
    HAS_FACENET = False

from preprocessing_pipeline.config import PreprocessingConfig

logger = logging.getLogger(__name__)


@dataclass
class DetectedFace:
    """Represents a single detected facial bounding box and confidence score."""
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2) in pixel coordinates
    confidence: float                # Detection confidence [0.0, 1.0]
    area: int                        # Area in pixels (w * h)
    is_primary: bool = False         # Whether selected as the primary face for CNN

    def to_dict(self) -> Dict[str, Any]:
        return {
            "bbox": list(self.bbox),
            "confidence": float(self.confidence),
            "area": int(self.area),
            "is_primary": bool(self.is_primary)
        }


@dataclass
class FrameDetectionResult:
    """Encapsulates the complete detection output for a single video frame."""
    success: bool
    num_faces_detected: int
    primary_bbox: Optional[Tuple[int, int, int, int]] = None
    primary_confidence: Optional[float] = None
    all_faces: List[DetectedFace] = field(default_factory=list)
    error_message: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "success": self.success,
            "num_faces_detected": self.num_faces_detected,
            "primary_bbox": list(self.primary_bbox) if self.primary_bbox else None,
            "primary_confidence": self.primary_confidence,
            "all_faces": [face.to_dict() for face in self.all_faces],
            "error_message": self.error_message,
            "metadata": self.metadata
        }


class FaceDetector:
    """Production-grade face detector supporting GPU MTCNN and explicit Haar testing."""

    def __init__(self, config: Optional[PreprocessingConfig] = None):
        self.config = config or PreprocessingConfig()
        self.detector_type = self.config.detector_type.lower()
        self.min_confidence = self.config.min_face_confidence
        self.min_size = self.config.min_face_size
        self._init_detector()

    def _init_detector(self) -> None:
        """Initializes detector according to strict configuration rules."""
        if self.detector_type == "auto":
            if not HAS_FACENET:
                raise RuntimeError(
                    "detector_type='auto' requires 'facenet_pytorch', but it is not installed. "
                    "Auto mode will NOT silently fall back to Haar cascade."
                )
            if not torch.cuda.is_available():
                raise RuntimeError(
                    "detector_type='auto' requires an available CUDA device for GPU MTCNN. "
                    "CUDA is not available. Auto mode will NOT silently fall back to Haar cascade. "
                    "If CPU Haar is explicitly intended, specify detector_type='haar'."
                )
            try:
                self.device = torch.device("cuda")
                self.mtcnn = MTCNN(
                    keep_all=True,
                    select_largest=False,
                    min_face_size=self.min_size[0],
                    device=self.device,
                    post_process=False
                )
                self.backend_name = "mtcnn_gpu"
                logger.info("Initialized GPU MTCNN face detector on %s", torch.cuda.get_device_name(0))
            except Exception as e:
                raise RuntimeError(
                    f"Failed to initialize GPU MTCNN in auto mode: {e}. "
                    f"Auto mode strictly rejects silent fallback to Haar."
                ) from e

        elif self.detector_type == "mtcnn":
            if not HAS_FACENET:
                raise RuntimeError("facenet_pytorch is not installed.")
            device_str = "cuda" if torch.cuda.is_available() else "cpu"
            self.device = torch.device(device_str)
            self.mtcnn = MTCNN(
                keep_all=True,
                select_largest=False,
                min_face_size=self.min_size[0],
                device=self.device,
                post_process=False
            )
            self.backend_name = f"mtcnn_{device_str}"
            logger.info("Initialized MTCNN on %s", device_str)

        elif self.detector_type == "haar":
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            self.haar_cascade = cv2.CascadeClassifier(cascade_path)
            if self.haar_cascade.empty():
                raise RuntimeError(f"Failed to load OpenCV Haar cascade from {cascade_path}")
            self.backend_name = "haar_cpu"
            logger.info("Initialized explicit CPU Haar Cascade detector.")

        else:
            raise ValueError(
                f"Unknown detector_type '{self.detector_type}'. "
                f"Supported options are 'auto', 'mtcnn', 'haar'."
            )

    def detect_faces(
        self,
        frame_rgb: np.ndarray,
        metadata: Optional[Dict[str, Any]] = None
    ) -> FrameDetectionResult:
        """Detects faces in an RGB frame, records all detections, and selects primary face.

        Args:
            frame_rgb: RGB image as uint8 numpy array (H, W, 3).
            metadata: Optional dictionary with video/frame identifiers to attach.

        Returns:
            FrameDetectionResult containing all candidates and deterministic primary face.
        """
        meta = dict(metadata) if metadata else {}

        # 1. Validate Input Frame
        if frame_rgb is None or not isinstance(frame_rgb, np.ndarray) or frame_rgb.size == 0:
            return FrameDetectionResult(
                success=False,
                num_faces_detected=0,
                error_message="Invalid, empty, or unreadable frame array.",
                metadata=meta
            )

        if len(frame_rgb.shape) != 3 or frame_rgb.shape[2] != 3:
            return FrameDetectionResult(
                success=False,
                num_faces_detected=0,
                error_message=f"Expected 3-channel RGB image, got shape {frame_rgb.shape}.",
                metadata=meta
            )

        h, w, _ = frame_rgb.shape

        # 2. Execute Detection Backend
        try:
            if "mtcnn" in self.backend_name:
                raw_boxes, raw_scores = self._detect_mtcnn(frame_rgb)
            else:
                raw_boxes, raw_scores = self._detect_haar(frame_rgb)
        except Exception as e:
            logger.error("Detection backend failure: %s", e)
            return FrameDetectionResult(
                success=False,
                num_faces_detected=0,
                error_message=f"Detector execution error: {str(e)}",
                metadata=meta
            )

        if raw_boxes is None or len(raw_boxes) == 0:
            return FrameDetectionResult(
                success=False,
                num_faces_detected=0,
                metadata=meta
            )

        # 3. Filter & Sanitize Candidate Bounding Boxes
        valid_faces: List[DetectedFace] = []
        for bbox, score in zip(raw_boxes, raw_scores):
            if score < self.min_confidence:
                continue

            x1, y1, x2, y2 = [int(round(coord)) for coord in bbox]

            # Clamp coordinates to image boundaries
            x1_clamped = max(0, min(x1, w - 1))
            y1_clamped = max(0, min(y1, h - 1))
            x2_clamped = max(0, min(x2, w))
            y2_clamped = max(0, min(y2, h))

            box_w = x2_clamped - x1_clamped
            box_h = y2_clamped - y1_clamped

            # Validate dimensions and minimum size
            if box_w < self.min_size[0] or box_h < self.min_size[1]:
                continue

            area = box_w * box_h
            valid_faces.append(
                DetectedFace(
                    bbox=(x1_clamped, y1_clamped, x2_clamped, y2_clamped),
                    confidence=float(round(float(score), 6)),
                    area=area,
                    is_primary=False
                )
            )

        if not valid_faces:
            return FrameDetectionResult(
                success=False,
                num_faces_detected=0,
                metadata=meta
            )

        # 4. Deterministic Primary Face Selection Strategy
        # Strategy: Select the candidate with the LARGEST AREA.
        # Tie-breakers: 1) higher confidence, 2) top-left x1, 3) top-left y1.
        valid_faces.sort(
            key=lambda f: (f.area, f.confidence, -f.bbox[0], -f.bbox[1]),
            reverse=True
        )

        # Mark top face as primary
        valid_faces[0].is_primary = True
        primary_face = valid_faces[0]

        return FrameDetectionResult(
            success=True,
            num_faces_detected=len(valid_faces),
            primary_bbox=primary_face.bbox,
            primary_confidence=primary_face.confidence,
            all_faces=valid_faces,
            metadata=meta
        )

    def _detect_mtcnn(self, frame_rgb: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Runs MTCNN on an RGB frame."""
        boxes, probs = self.mtcnn.detect(frame_rgb)
        if boxes is None or probs is None:
            return None, None
        return boxes, probs

    def _detect_haar(self, frame_rgb: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Runs OpenCV Haar Cascade on a grayscale converted frame."""
        gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
        rects = self.haar_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=self.min_size
        )
        if len(rects) == 0:
            return None, None

        # Convert [x, y, w, h] to [x1, y1, x2, y2] and assign dummy confidence 1.0
        boxes = []
        scores = []
        for (x, y, w, h) in rects:
            boxes.append([x, y, x + w, y + h])
            scores.append(1.0)

        return np.array(boxes, dtype=np.float32), np.array(scores, dtype=np.float32)
