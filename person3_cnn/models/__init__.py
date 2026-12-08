"""
LucentCNN Model Package — Person 3 Deliverable
Deepfake Detection CNN Architecture (Trained from scratch, zero pretrained weights)
"""

from .lucent_cnn import LucentCNN, ConvBlock, build_lucent_cnn

__all__ = ["LucentCNN", "ConvBlock", "build_lucent_cnn"]
__version__ = "1.0.0"
