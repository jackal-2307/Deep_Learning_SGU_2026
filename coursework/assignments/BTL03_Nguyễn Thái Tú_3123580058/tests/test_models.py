import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pytorch_models import (
    MLP, CNN, GenderCNN, EmotionCNN, GaussianMLP,
    CnnLSTM, SegNet, VehicleDetector,
)


class ModelOutputTests(unittest.TestCase):
    def test_all_model_output_shapes(self):
        cases = [
            (MLP(), torch.randn(2, 28, 28), (2, 10)),
            (CNN(), torch.randn(2, 1, 28, 28), (2, 10)),
            (GenderCNN(), torch.randn(2, 1, 64, 64), (2, 2)),
            (EmotionCNN(), torch.randn(2, 1, 48, 48), (2, 7)),
            (GaussianMLP(), torch.randn(2, 2), (2, 1)),
            (CnnLSTM(), torch.randn(2, 8, 28, 28, 1), (2, 1)),
            (SegNet(), torch.randn(1, 1, 96, 96), (1, 7, 96, 96)),
            (VehicleDetector(), torch.randn(2, 3, 64, 64), (2, 1)),
        ]
        for model, inputs, expected_shape in cases:
            with self.subTest(model=model.__class__.__name__):
                model.eval()
                with torch.no_grad():
                    output = model(inputs)
                self.assertEqual(tuple(output.shape), expected_shape)
