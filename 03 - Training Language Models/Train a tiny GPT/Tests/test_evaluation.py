import math
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from tiny_gpt.evaluation import evaluate


class TestEvaluation(unittest.TestCase):
    def test_weighted_loss_and_mode(self):
        class ToyModel(nn.Module):
            def forward(self, x):
                self.assert_not_training()
                return F.one_hot(x, num_classes=3).float() * 2

            def assert_not_training(self):
                if self.training or torch.is_grad_enabled():
                    raise AssertionError("Expected eval and no gradients")

        model = ToyModel().train()
        x1, y1 = torch.tensor([[0, 1]]), torch.tensor([[0, 1]])
        x2, y2 = torch.tensor([[0, 1]]), torch.tensor([[2, -100]])
        result = evaluate(model, [(x1, y1), (x2, y2)], "cpu")
        expected = F.cross_entropy(
            F.one_hot(torch.tensor([0, 1, 0]), 3).float() * 2,
            torch.tensor([0, 1, 2]),
        ).item()
        self.assertEqual(result["tokens"], 3)
        self.assertAlmostEqual(result["loss"], expected, places=6)
        self.assertAlmostEqual(result["perplexity"], math.exp(expected), places=5)
        self.assertTrue(model.training)

    def test_uniform_logits(self):
        model = nn.Sequential(nn.Embedding(3, 4), nn.Linear(4, 3)).eval()
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
        ids = torch.tensor([[0, 1]])
        result = evaluate(model, [(ids, ids)], "cpu")
        self.assertAlmostEqual(result["perplexity"], 3, places=5)
        self.assertFalse(model.training)

    def test_no_valid_targets(self):
        model = nn.Embedding(3, 3).train()
        ids = torch.tensor([[0, 1]])
        with self.assertRaises(ValueError):
            evaluate(model, [(ids, torch.full_like(ids, -100))], "cpu")
        self.assertTrue(model.training)


if __name__ == "__main__":
    unittest.main()
