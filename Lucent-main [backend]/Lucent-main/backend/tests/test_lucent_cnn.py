"""Unit & regression tests for scratch-trained LucentCNN forensic signal.

Tests model loading, parameter count calculation, inference, CPU fallback,
insufficient face coverage handling, video frame aggregation, configuration toggles,
and pipeline integration.
"""

import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from lucent import config, lucent_cnn, pipeline


@pytest.fixture(scope="module")
def classifier():
    clf = lucent_cnn.get_classifier()
    assert clf is not None, "LucentCNN classifier instance could not be retrieved"
    assert clf.ok is True, f"LucentCNN failed to load from {clf.checkpoint_path}"
    return clf


def test_checkpoint_and_parameters(classifier):
    """A. Checkpoint loading & parameter count verification."""
    assert classifier.ok is True
    assert classifier.model is not None
    assert classifier.model.training is False  # Must be in eval() mode
    
    # Calculate parameter count directly from model parameters
    calculated_params = sum(p.numel() for p in classifier.model.parameters())
    assert classifier.param_count == calculated_params
    assert calculated_params > 1_000_000  # Non-trivial deep architecture
    assert classifier.checkpoint_epoch == 11
    assert "best_lucent_cnn.pt" in str(classifier.checkpoint_path)


def test_crop_inference_logits_and_probability(classifier):
    """B. Single & batch 224x224 crop inference."""
    # Synthetic face crop (224, 224, 3) in BGR format
    dummy_crop = np.random.randint(0, 256, (224, 224, 3), dtype=np.uint8)
    
    probs = classifier.predict_batch([dummy_crop])
    assert len(probs) == 1
    p = probs[0]
    assert isinstance(p, float)
    assert 0.0 <= p <= 1.0


def test_cpu_fallback():
    """C. CPU fallback device handling."""
    clf_cpu = lucent_cnn.LucentCNNClassifier()
    # Force CPU device
    clf_cpu.device = torch.device("cpu")
    clf_cpu.model.to(clf_cpu.device)
    clf_cpu.model.eval()
    
    dummy_crop = np.random.randint(0, 256, (224, 224, 3), dtype=np.uint8)
    probs = clf_cpu.predict_batch([dummy_crop])
    assert len(probs) == 1
    assert 0.0 <= probs[0] <= 1.0


def test_zero_faces_insufficient_coverage():
    """D. Low face coverage safely handles missing faces."""
    # Synthetic plain black background frames with no faces
    black_frames = [np.zeros((480, 640, 3), dtype=np.uint8) for _ in range(8)]
    res = lucent_cnn.analyze(black_frames)
    
    assert res["available"] is True
    assert res["faces_found"] == 0
    assert res["face_coverage"] == 0.0
    assert res["low_confidence"] is True
    assert res["classification"] == "inconclusive"
    assert "No detectable faces" in res["finding"] or "inconclusive" in res["finding"]


def test_video_aggregation_multi_frame():
    """E. Multi-frame aggregation with dummy face."""
    import cv2
    # Create frames with a bright rectangle to simulate detectable region if needed
    frames = [np.random.randint(50, 200, (480, 640, 3), dtype=np.uint8) for _ in range(10)]
    res = lucent_cnn.analyze(frames)
    
    assert res["available"] is True
    assert "score" in res
    assert "fake_score" in res
    assert "classification" in res
    assert res["model"] == "LucentCNN"
    assert res["checkpoint"] == "Epoch 11"
    assert res["parameters"] == sum(p.numel() for p in lucent_cnn.get_classifier().model.parameters())


def test_config_disable_signal(tmp_path):
    """F. LUCENT_CNN_ENABLED=False disables without breaking pipeline."""
    orig_val = config.LUCENT_CNN_ENABLED
    try:
        config.LUCENT_CNN_ENABLED = False
        dummy_file = tmp_path / "test.jpg"
        import cv2
        img = np.full((224, 224, 3), 128, dtype=np.uint8)
        cv2.imwrite(str(dummy_file), img)
        
        result = pipeline.run_analysis(
            case_id="test_disabled_cnn",
            file_path=str(dummy_file),
            filename="test.jpg",
            mime_type="image/jpeg"
        )
        assert result["status"] == "completed"
        # Scratch CNN should not be in evidence or scores when disabled
        assert "scratch_cnn" not in result["signal_details"]
    finally:
        config.LUCENT_CNN_ENABLED = orig_val


def test_pipeline_integration_with_cnn(tmp_path):
    """G. Full pipeline integration produces independent scratch_cnn signal."""
    orig_val = config.LUCENT_CNN_ENABLED
    try:
        config.LUCENT_CNN_ENABLED = True
        dummy_file = tmp_path / "test_active.jpg"
        import cv2
        img = np.full((224, 224, 3), 128, dtype=np.uint8)
        cv2.imwrite(str(dummy_file), img)
        
        result = pipeline.run_analysis(
            case_id="test_active_cnn",
            file_path=str(dummy_file),
            filename="test_active.jpg",
            mime_type="image/jpeg"
        )
        assert result["status"] == "completed"
        assert "scratch_cnn" in result["signal_details"]
        assert result["signal_details"]["scratch_cnn"]["model"] == "LucentCNN"
        assert result["signal_details"]["scratch_cnn"]["checkpoint"] == "Epoch 11"
        
        evidence_signals = [e["signal"] for e in result["evidence"]]
        assert "Lucent CNN" in evidence_signals
        
        # Verify fusion weights and inputs were NOT modified
        assert "scratch_cnn" not in result["fusion"]["signals_used"]
    finally:
        config.LUCENT_CNN_ENABLED = orig_val
