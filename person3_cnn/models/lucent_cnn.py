"""
LUCENT CNN — Custom Deepfake Detection Architecture
Person 3 Deliverable (models/lucent_cnn.py)

Designed for scratch training on deepfake face crops (e.g. FaceForensics++ 224x224).
Architecture:
  Input (3, 224, 224)
  -> Conv Block 1 (3 -> 32)   + MaxPool -> (32, 112, 112)
  -> Conv Block 2 (32 -> 64)  + MaxPool -> (64, 56, 56)
  -> Conv Block 3 (64 -> 128) + MaxPool -> (128, 28, 28)
  -> Conv Block 4 (128 -> 256)+ MaxPool -> (256, 14, 14)
  -> Conv Block 5 (256 -> 512)+ MaxPool -> (512, 7, 7)
  -> Global Average Pooling               -> (512, 1, 1)
  -> Dropout (0.4)                        -> (512,)
  -> Linear (512 -> 2)                    -> (2,) [REAL / FAKE]

Zero pretrained weights used. Kaiming He Initialization applied throughout.
"""

import os
import json
import math
from typing import List, Tuple, Dict, Any, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """
    Convolutional Block with optional residual shortcut, Batch Normalization, and SiLU/ReLU.
    Double convolution per block preserves high-frequency spatial artifact features.
    """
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
    """
    LucentCNN Architecture — 5-Block Custom Deepfake Classifier.
    """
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

        # 5 Convolutional Blocks + MaxPool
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

        # Global Average Pooling & Regularization
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(p=dropout_rate)

        # Classification Linear Layer
        self.classifier = nn.Linear(block_channels[-1], num_classes)

        # Apply custom initialization (no pretrained weights)
        self._initialize_weights()

    def _initialize_weights(self):
        """
        Apply He/Kaiming Normal initialization optimized for training from scratch.
        """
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
        """
        Forward pass.
        Input shape: [batch_size, in_channels, H, W]
        Output shape: [batch_size, num_classes] (logits for REAL / FAKE)
        """
        for block, pool in zip(self.blocks, self.pools):
            x = block(x)
            x = pool(x)

        x = self.global_pool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        logits = self.classifier(x)
        return logits

    def get_parameter_count(self) -> Dict[str, int]:
        """
        Calculates total, trainable, and non-trainable parameter count.
        """
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "non_trainable_parameters": total_params - trainable_params
        }

    def estimate_memory_mb(self, batch_size: int = 2, input_size: Tuple[int, int] = (224, 224)) -> Dict[str, float]:
        """
        Estimates tensor memory consumption for forward + backward pass in Megabytes.
        """
        param_bytes = sum(p.numel() * 4 for p in self.parameters())  # FP32 = 4 bytes
        
        # Estimate feature map activations across 5 blocks
        h, w = input_size
        activation_elements = 0
        curr_in = self.in_channels
        
        for out_ch in self.block_channels:
            # 2 conv activations per block
            activation_elements += batch_size * out_ch * h * w * 2
            # After maxpool
            h, w = h // 2, w // 2

        # GAP & Classifier
        activation_elements += batch_size * self.block_channels[-1] + batch_size * self.num_classes

        activation_bytes = activation_elements * 4
        gradient_bytes = param_bytes  # FP32 gradients match params

        total_bytes = param_bytes + activation_bytes + gradient_bytes
        return {
            "parameter_memory_mb": round(param_bytes / (1024 * 1024), 3),
            "activation_memory_mb": round(activation_bytes / (1024 * 1024), 3),
            "gradient_memory_mb": round(gradient_bytes / (1024 * 1024), 3),
            "total_estimated_memory_mb": round(total_bytes / (1024 * 1024), 3)
        }

    def get_config(self) -> Dict[str, Any]:
        """
        Returns model configuration dictionary for serialization.
        """
        return {
            "model_name": "LucentCNN",
            "in_channels": self.in_channels,
            "num_classes": self.num_classes,
            "block_channels": self.block_channels,
            "kernel_size": self.kernel_size,
            "dropout_rate": self.dropout_rate,
            "use_residual": self.use_residual,
            "activation_type": self.activation_type,
            "weight_init": self.weight_init
        }

    def save_config(self, filepath: str):
        """
        Saves model config to JSON file.
        """
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        with open(filepath, "w") as f:
            json.dump(self.get_config(), f, indent=2)

    @classmethod
    def from_config(cls, config_or_path: Any) -> "LucentCNN":
        """
        Instantiates LucentCNN model from a JSON config file path or dictionary.
        """
        if isinstance(config_or_path, (str, os.PathLike)):
            with open(config_or_path, "r") as f:
                config = json.load(f)
        elif isinstance(config_or_path, dict):
            config = config_or_path
        else:
            config = {}

        return cls(
            in_channels=config.get("in_channels", 3),
            num_classes=config.get("num_classes", 2),
            block_channels=config.get("block_channels", [32, 64, 128, 256, 512]),
            kernel_size=config.get("kernel_size", 3),
            dropout_rate=config.get("dropout_rate", 0.4),
            use_residual=config.get("use_residual", True),
            activation_type=config.get("activation_type", "SiLU"),
            weight_init=config.get("weight_init", "kaiming_normal")
        )


def build_lucent_cnn(config_path: Optional[str] = None) -> LucentCNN:
    """
    Factory function to construct LucentCNN.
    """
    if config_path and os.path.exists(config_path):
        return LucentCNN.from_config(config_path)
    return LucentCNN()


def run_sanity_test() -> bool:
    """
    Simple sanity test required by Lucent CNN Team Structure PDF:
    Input: [2, 3, 224, 224]
    Output: [2, 2]
    """
    print("=" * 60)
    print("LUCENT CNN ARCHITECTURE SANITY TEST (PERSON 3 DELIVERABLE)")
    print("=" * 60)

    # 1. Instantiate model
    model = LucentCNN()
    model.eval()

    # 2. Prepare dummy tensor [2, 3, 224, 224]
    dummy_input = torch.randn(2, 3, 224, 224)
    print(f"[*] Input shape:  {list(dummy_input.shape)}")

    # 3. Forward pass
    with torch.no_grad():
        output = model(dummy_input)

    print(f"[*] Output shape: {list(output.shape)}")

    # 4. Verify shape
    expected_shape = [2, 2]
    actual_shape = list(output.shape)

    assert actual_shape == expected_shape, f"Shape mismatch! Expected {expected_shape}, got {actual_shape}"

    # 5. Parameter Count & Memory Usage
    params = model.get_parameter_count()
    memory = model.estimate_memory_mb(batch_size=2, input_size=(224, 224))

    print(f"[*] Total Parameters: {params['total_parameters']:,} ({params['total_parameters']/1e6:.2f}M)")
    print(f"[*] Estimated Memory: {memory['total_estimated_memory_mb']} MB (Batch size 2)")
    print("-" * 60)
    print("[SUCCESS] SANITY TEST PASSED: Input [2, 3, 224, 224] -> Output [2, 2]")
    print("=" * 60)
    return True


if __name__ == "__main__":
    run_sanity_test()
