"""Central Configuration for CNN Data Preprocessing Pipeline.

All hyperparameters (target resolution, detector backend, frame sampling rate,
crop padding margins, output directories) are defined here.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple, List, Optional

@dataclass
class PreprocessingConfig:
    # Target Image Specification (Custom CNN requirement)
    target_size: Tuple[int, int] = (224, 224)
    color_mode: str = "RGB"
    output_quality: int = 95
    
    # Frame Sampling Configuration
    frames_per_video: int = 8
    sampling_strategy: str = "uniform"  # "uniform", "first_n", "random"
    
    # Face Detection & Geometry Configuration
    # Options: "auto" (Strict GPU MTCNN when CUDA is available, fails if unavailable),
    #          "mtcnn" (Explicit MTCNN),
    #          "haar" (Explicit CPU Haar Cascade for lightweight testing)
    # NOTE: Never silently falls back from MTCNN to Haar in auto mode.
    detector_type: str = "auto"
    min_face_confidence: float = 0.90  # Configurable threshold (initial default: 0.90)
    keep_all_detections: bool = True   # Preserve all candidate bounding boxes in metadata
    margin_scale: float = 1.25         # Contextual bounding box expansion factor
    min_face_size: Tuple[int, int] = (50, 50)
    select_largest_face: bool = True
    safe_no_face_fallback: bool = False  # False: Do not fabricate face crops if detection fails
    
    # Performance & Hardware
    num_workers: int = 8
    device: str = "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") != "" else "cpu"
    
    # Paths (Configurable and isolated)
    dataset_root: Path = Path(r"c:\CORE\Hack\PES\LUCIENT_AI\dataset\FaceForensics ++ (C23)\FaceForensics++_C23")
    output_dir: Path = Path(r"c:\CORE\Hack\PES\LUCIENT_AI\datasets\cnn_ready_224")
    
    # Partition Rules (FaceForensics++ Canonical Split)
    train_source_max_id: int = 719  # IDs 000-719 -> Train
    val_source_max_id: int = 859    # IDs 720-859 -> Val
    # IDs 860-999 -> Test
    
    # Supported manipulation categories
    manipulation_types: List[str] = field(default_factory=lambda: [
        "Deepfakes",
        "Face2Face",
        "FaceSwap",
        "NeuralTextures",
        "FaceShifter"
    ])

    def get_split_for_source_id(self, source_id: int) -> str:
        """Determines data partition strictly by source identity."""
        if source_id <= self.train_source_max_id:
            return "train"
        elif source_id <= self.val_source_max_id:
            return "val"
        else:
            return "test"
