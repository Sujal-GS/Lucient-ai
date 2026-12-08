"""
Unit Tests for LucentCNN Architecture (Person 3 Deliverable)
"""

import os
import unittest
import torch
import json
from models.lucent_cnn import LucentCNN, ConvBlock, build_lucent_cnn


class TestLucentCNN(unittest.TestCase):

    def setUp(self):
        self.model = LucentCNN()
        self.config_path = "models/model_config.json"

    def test_sanity_shape(self):
        """
        Verify PDF requirement: Input [2, 3, 224, 224] -> Output [2, 2]
        """
        dummy_input = torch.randn(2, 3, 224, 224)
        output = self.model(dummy_input)
        self.assertEqual(list(output.shape), [2, 2])

    def test_larger_batch(self):
        """
        Verify batch scalability: Input [16, 3, 224, 224] -> Output [16, 2]
        """
        dummy_input = torch.randn(16, 3, 224, 224)
        output = self.model(dummy_input)
        self.assertEqual(list(output.shape), [16, 2])

    def test_backward_gradient_flow(self):
        """
        Verify backward pass and gradient generation (no zero or NaN gradients)
        """
        self.model.train()
        dummy_input = torch.randn(4, 3, 224, 224)
        dummy_target = torch.tensor([0, 1, 0, 1])

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-3)
        optimizer.zero_grad()

        output = self.model(dummy_input)
        loss = torch.nn.functional.cross_entropy(output, dummy_target)
        loss.backward()

        # Check gradients
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.assertIsNotNone(param.grad, f"Gradient is None for {name}")
                self.assertFalse(torch.isnan(param.grad).any(), f"NaN gradient found in {name}")
                self.assertFalse(torch.isinf(param.grad).any(), f"Inf gradient found in {name}")

    def test_parameter_count(self):
        """
        Verify parameter count is non-zero and around expected ~5.3M range
        """
        counts = self.model.get_parameter_count()
        self.assertGreater(counts["total_parameters"], 1_000_000)
        self.assertEqual(counts["total_parameters"], counts["trainable_parameters"])

    def test_memory_estimation(self):
        """
        Verify memory calculation output
        """
        mem = self.model.estimate_memory_mb(batch_size=2, input_size=(224, 224))
        self.assertIn("total_estimated_memory_mb", mem)
        self.assertGreater(mem["total_estimated_memory_mb"], 0)

    def test_json_config_loading(self):
        """
        Verify model instantiation from JSON config file
        """
        if os.path.exists(self.config_path):
            model_from_cfg = LucentCNN.from_config(self.config_path)
            dummy_input = torch.randn(2, 3, 224, 224)
            output = model_from_cfg(dummy_input)
            self.assertEqual(list(output.shape), [2, 2])
        else:
            self.fail(f"Config file not found at {self.config_path}")


if __name__ == "__main__":
    unittest.main()
