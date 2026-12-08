"""Pretrained deepfake image-classifier wrapper.

Loads a Hugging Face image-classification model once per model id and exposes a
simple `predict_fake_prob` returning P(fake) in [0, 1]. The "fake" class index is
resolved dynamically from the model's `id2label` so we never accidentally invert
the authentic/fake probability.

If torch/transformers or the weights are unavailable, `is_available()` returns
False and callers fall back to classical heuristics.
"""
import logging
import threading
from typing import List, Optional

import numpy as np

logger = logging.getLogger("lucent.deepfake_model")

_MODELS = {}
_LOCK = threading.Lock()

_FAKE_TOKENS = ("fake", "deepfake", "manipulated", "synthetic", "spoof", "ai")


class DeepfakeClassifier:
    def __init__(self, model_id: str):
        self.model_id = model_id
        self.ok = False
        self._proc = None
        self._model = None
        self._torch = None
        self._device = "cpu"
        self._fake_idx = 1
        self._is_timm_xception = False
        self.input_size = None
        self.checkpoint_path = None
        self._load()

    def _load(self):
        try:
            import os
            import json
            from pathlib import Path
            import torch

            self._torch = torch
            self._device = "cuda" if torch.cuda.is_available() else "cpu"

            # Check if model_id is a local Xception directory or weight path
            model_path = Path(self.model_id)
            if model_path.exists():
                import timm
                import torchvision.transforms as T
                
                weights_file = model_path if model_path.is_file() else model_path / "xception_ffpp_best.pth"
                config_file = model_path.parent / "config.json" if model_path.is_file() else model_path / "config.json"

                self._model = timm.create_model("xception", pretrained=False, num_classes=2)
                if weights_file.exists():
                    state_dict = torch.load(str(weights_file), map_location="cpu")
                    self._model.load_state_dict(state_dict)
                    logger.info("Loaded custom Xception weights from %s", weights_file)
                else:
                    logger.warning("Weights file %s not found, using raw timm xception", weights_file)

                id2label = {0: "Real", 1: "Fake"}
                img_size = 299
                norm_mean, norm_std = [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]
                if config_file.exists():
                    with open(config_file) as f:
                        cfg = json.load(f)
                        if "id2label" in cfg:
                            id2label = cfg["id2label"]
                        # Read preprocessing params from the SAME config.json
                        # train_xception.py writes, instead of hardcoding them
                        # a second time here -- keeps inference guaranteed
                        # consistent with whatever training actually used.
                        if "input_size" in cfg and len(cfg["input_size"]) == 3:
                            img_size = cfg["input_size"][-1]
                        if "mean" in cfg:
                            norm_mean = cfg["mean"]
                        if "std" in cfg:
                            norm_std = cfg["std"]

                self._model.to(self._device)
                self._model.eval()
                self._is_timm_xception = True
                self._fake_idx = self._resolve_fake_index(id2label)
                self.input_size = [img_size, img_size]
                self.checkpoint_path = str(weights_file.resolve()) if weights_file.exists() else None
                self._transform = T.Compose([
                    T.Resize((img_size, img_size)),
                    T.ToTensor(),
                    T.Normalize(mean=norm_mean, std=norm_std)
                ])
                self.ok = True
                logger.info("Loaded Xception model '%s' checkpoint=%s on %s (id2label=%s, fake_idx=%d, input_size=%s)",
                            self.model_id, self.checkpoint_path, self._device, id2label, self._fake_idx, self.input_size)
                return

            # Default: Hugging Face AutoModel
            from transformers import AutoImageProcessor, AutoModelForImageClassification

            self._proc = AutoImageProcessor.from_pretrained(self.model_id)
            self._model = AutoModelForImageClassification.from_pretrained(self.model_id)
            self._model.to(self._device)
            self._model.eval()
            id2label = self._model.config.id2label or {}
            self._fake_idx = self._resolve_fake_index(id2label)
            self.ok = True
            logger.info("Loaded HF model '%s' on %s (id2label=%s, fake_idx=%d)",
                        self.model_id, self._device, id2label, self._fake_idx)
        except Exception as exc:  # torch missing, no internet, bad id, etc.
            logger.warning("Deepfake model '%s' unavailable: %s", self.model_id, exc)
            self.ok = False

    @staticmethod
    def _resolve_fake_index(id2label: dict) -> int:
        for idx, label in id2label.items():
            if any(tok in str(label).lower() for tok in _FAKE_TOKENS):
                return int(idx)
        # Common convention: label 1 == fake.
        return 1 if len(id2label) >= 2 else 0

    def predict_batch(self, images_bgr: List[np.ndarray]) -> List[float]:
        """Return P(fake) for each BGR image. Empty input -> []."""
        if not self.ok or not images_bgr:
            return []
        from PIL import Image

        torch = self._torch
        pil = [Image.fromarray(img[:, :, ::-1]) for img in images_bgr]  # BGR->RGB
        probs: List[float] = []
        bs = 16

        with torch.no_grad():
            for i in range(0, len(pil), bs):
                batch = pil[i : i + bs]
                if self._is_timm_xception:
                    tensors = torch.stack([self._transform(img) for img in batch]).to(self._device)
                    logits = self._model(tensors)
                else:
                    inputs = self._proc(images=batch, return_tensors="pt")
                    inputs = {k: v.to(self._device) for k, v in inputs.items()}
                    logits = self._model(**inputs).logits
                
                p = torch.softmax(logits, dim=-1)[:, self._fake_idx].tolist()
                probs.extend(p)
        return probs


def get_model(model_id: str) -> Optional[DeepfakeClassifier]:
    with _LOCK:
        if model_id not in _MODELS:
            _MODELS[model_id] = DeepfakeClassifier(model_id)
        clf = _MODELS[model_id]
    return clf if clf.ok else None
