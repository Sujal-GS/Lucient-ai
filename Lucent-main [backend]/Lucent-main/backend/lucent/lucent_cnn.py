"""LucentCNN custom scratch-trained neural forensic signal adapter.

Loads and serves the custom 5-block residual LucentCNN trained completely from scratch
on 224x224 FaceForensics++ face crops (Epoch 11 best validation checkpoint).
Zero pretrained weights. Operates in eval() and inference_mode().
"""

import logging
import threading
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image

from . import config, media

logger = logging.getLogger("lucent.scratch_cnn")

_MODEL_INSTANCE = None
_LOCK = threading.Lock()


class ConvBlock(nn.Module):
    """Convolutional Block with residual shortcut, Batch Normalization, and SiLU."""
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        use_residual: bool = True,
        activation_type: str = "SiLU"
    ):
        super().__init__()
        self.use_residual = use_residual
        padding = kernel_size // 2

        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=kernel_size, padding=padding, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)

        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=kernel_size, padding=padding, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        if activation_type.lower() == "silu":
            self.act = nn.SiLU(inplace=True)
        else:
            self.act = nn.ReLU(inplace=True)

        if self.use_residual and in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        elif self.use_residual:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.shortcut is not None:
            out += self.shortcut(residual)
        return self.act(out)


class LucentCNN(nn.Module):
    """LucentCNN Architecture -- 5-Block Custom Residual Deepfake Classifier."""
    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 2,
        block_channels: Optional[List[int]] = None,
        kernel_size: int = 3,
        dropout_rate: float = 0.4,
        use_residual: bool = True,
        activation_type: str = "SiLU",
        weight_init: str = "kaiming_normal"
    ):
        super().__init__()
        if block_channels is None:
            block_channels = [32, 64, 128, 256, 512]

        self.in_channels = in_channels
        self.num_classes = num_classes
        self.block_channels = block_channels
        self.kernel_size = kernel_size
        self.dropout_rate = dropout_rate
        self.use_residual = use_residual
        self.activation_type = activation_type
        self.weight_init = weight_init

        self.blocks = nn.ModuleList()
        self.pools = nn.ModuleList()

        curr_in = in_channels
        for out_ch in block_channels:
            self.blocks.append(
                ConvBlock(
                    in_channels=curr_in,
                    out_channels=out_ch,
                    kernel_size=kernel_size,
                    use_residual=use_residual,
                    activation_type=activation_type
                )
            )
            self.pools.append(nn.MaxPool2d(kernel_size=2, stride=2))
            curr_in = out_ch

        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(p=dropout_rate)
        self.classifier = nn.Linear(block_channels[-1], num_classes)
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block, pool in zip(self.blocks, self.pools):
            x = pool(block(x))
        x = self.global_pool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        return self.classifier(x)


class LucentCNNClassifier:
    """Thread-safe, singleton wrapper for LucentCNN inference."""
    def __init__(self, checkpoint_path: Optional[str] = None):
        self.ok = False
        self.checkpoint_path = checkpoint_path or str(config.LUCENT_CNN_CHECKPOINT)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device_name = torch.cuda.get_device_name(0) if self.device.type == "cuda" else "CPU"
        self.model: Optional[LucentCNN] = None
        self.checkpoint_epoch: Optional[int] = None
        self.param_count: int = 0
        self.input_size = [224, 224]
        self._transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        self._load()

    def _load(self):
        try:
            ckpt_p = Path(self.checkpoint_path)
            # Resolve relative to backend or root if needed
            if not ckpt_p.exists():
                candidates = [
                    Path(self.checkpoint_path),
                    config.BACKEND_DIR / self.checkpoint_path,
                    config.BACKEND_DIR.parent.parent / "person3_cnn/models/best_lucent_cnn.pt",
                    Path("person3_cnn/models/best_lucent_cnn.pt")
                ]
                for c in candidates:
                    if c.exists():
                        ckpt_p = c
                        break

            if not ckpt_p.exists():
                logger.warning("LucentCNN checkpoint not found at %s", self.checkpoint_path)
                self.ok = False
                return

            self.model = LucentCNN(
                in_channels=3,
                num_classes=2,
                block_channels=[32, 64, 128, 256, 512],
                dropout_rate=0.4,
                use_residual=True,
                activation_type="SiLU",
                weight_init="kaiming_normal"
            )

            checkpoint = torch.load(str(ckpt_p), map_location=self.device, weights_only=False)
            if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
                self.model.load_state_dict(checkpoint["model_state_dict"])
                self.checkpoint_epoch = checkpoint.get("epoch", 11)
            else:
                self.model.load_state_dict(checkpoint)
                self.checkpoint_epoch = 11

            self.model.to(self.device)
            self.model.eval()

            # Dynamically calculate parameter count from actual instantiated model
            self.param_count = sum(p.numel() for p in self.model.parameters())
            self.checkpoint_path = str(ckpt_p.resolve())
            self.ok = True
            logger.info(
                "Loaded LucentCNN (Epoch %s, %s params) on %s from %s",
                self.checkpoint_epoch, f"{self.param_count:,d}", self.device_name, self.checkpoint_path
            )
        except Exception as exc:
            logger.error("Failed to load LucentCNN: %s", exc)
            self.ok = False

    def predict_batch(self, images_bgr: List[np.ndarray]) -> List[float]:
        """Returns P(fake) for each face crop. Images are in BGR format."""
        if not self.ok or not images_bgr or self.model is None:
            return []

        pil_images = [Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)) for img in images_bgr]
        probs: List[float] = []
        batch_size = 16

        with torch.inference_mode():
            for i in range(0, len(pil_images), batch_size):
                batch = pil_images[i : i + batch_size]
                tensors = torch.stack([self._transform(img) for img in batch]).to(self.device)
                logits = self.model(tensors)
                # Class 0 = REAL, Class 1 = FAKE
                p_fake = torch.softmax(logits, dim=1)[:, 1].cpu().tolist()
                probs.extend(p_fake)

        return probs


def get_classifier() -> Optional[LucentCNNClassifier]:
    """Returns singleton LucentCNNClassifier instance."""
    global _MODEL_INSTANCE
    if _MODEL_INSTANCE is None:
        with _LOCK:
            if _MODEL_INSTANCE is None:
                clf = LucentCNNClassifier()
                if clf.ok:
                    _MODEL_INSTANCE = clf
    return _MODEL_INSTANCE


def _clamp(v: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, v))


def analyze(frames: List[np.ndarray]) -> dict:
    """Analyzes sampled media frames using the scratch-trained LucentCNN.
    
    Extracts face crops using media.crop_primary_face(), runs inference, and
    aggregates per-frame fake probabilities.
    """
    clf = get_classifier()
    if clf is None or not clf.ok or not frames:
        return {
            "available": False,
            "score": None,
            "fake_score": None,
            "finding": "Custom Neural Forensics model unavailable.",
            "classification": "inconclusive",
            "frames_analyzed": 0,
            "faces_found": 0,
            "frames_skipped": len(frames) if frames else 0,
            "face_coverage": 0.0,
            "low_confidence": True,
            "model": "LucentCNN",
            "checkpoint": "Unavailable",
            "parameters": 0
        }

    crops = []
    crop_dims = []
    faces_found = 0
    total_frames = len(frames)

    for frame in frames:
        face = media.crop_primary_face(frame, margin_scale=1.25)
        if face is not None:
            crops.append(face)
            crop_dims.append([int(face.shape[1]), int(face.shape[0])])
            faces_found += 1

    probs = clf.predict_batch(crops)
    coverage = faces_found / total_frames if total_frames else 0.0
    low_confidence = coverage < config.MIN_FACE_COVERAGE or not probs

    if not probs:
        return {
            "available": True,
            "score": 0.0,
            "fake_score": 0.0,
            "finding": f"No detectable faces in sampled frames (0/{total_frames}). Custom CNN analysis is inconclusive.",
            "classification": "inconclusive",
            "frames_analyzed": 0,
            "faces_found": 0,
            "frames_skipped": total_frames,
            "face_coverage": 0.0,
            "low_confidence": True,
            "model": "LucentCNN",
            "checkpoint": f"Epoch {clf.checkpoint_epoch}",
            "parameters": clf.param_count
        }

    arr = np.array(probs) * 100.0
    score = _clamp(float(0.6 * arr.mean() + 0.4 * np.percentile(arr, 80)))
    mean_fake_prob = float(arr.mean()) / 100.0

    if score >= 75:
        finding = "Strong manipulation indicators: the custom neural network flags high synthetic probability across facial frames."
    elif score >= 50:
        finding = "Moderate manipulation indicators: the custom neural network identifies likely facial synthesis artefacts."
    elif score >= 25:
        finding = "Minor manipulation likelihood reported by the custom neural network."
    else:
        finding = "Facial frames are classified as authentic by the custom neural network."

    if low_confidence:
        finding += (
            f" Note: a clear face was only detected in {faces_found} of {total_frames} sampled frames; "
            "this result has reduced confidence."
        )

    classification = "fake" if score >= 50.0 else "real"
    if low_confidence:
        classification = "inconclusive"

    return {
        "available": True,
        "score": round(score, 1),
        "fake_score": round(mean_fake_prob, 4),
        "finding": finding,
        "classification": classification,
        "frames_analyzed": len(probs),
        "faces_found": faces_found,
        "frames_skipped": total_frames - len(probs),
        "face_coverage": round(coverage, 3),
        "low_confidence": low_confidence,
        "model": "LucentCNN",
        "checkpoint": f"Epoch {clf.checkpoint_epoch}",
        "parameters": clf.param_count,
        "_debug": {
            "total_frames_sampled": total_frames,
            "faces_found": faces_found,
            "face_coverage_pct": round(coverage * 100.0, 1),
            "per_frame_fake_prob": [round(float(p), 4) for p in probs],
            "mean_fake_prob": round(mean_fake_prob, 4),
            "median_fake_prob": round(float(np.median(arr)) / 100.0, 4),
            "min_fake_prob": round(float(arr.min()) / 100.0, 4),
            "max_fake_prob": round(float(arr.max()) / 100.0, 4),
            "frames_classified_fake": int(np.sum(arr >= 50.0)),
            "frames_classified_real": int(np.sum(arr < 50.0)),
            "face_crop_dims_wh": crop_dims,
            "device": clf.device_name,
            "param_count": clf.param_count,
            "aggregation_method": "0.6*mean + 0.4*p80(per-frame fake prob)"
        }
    }
