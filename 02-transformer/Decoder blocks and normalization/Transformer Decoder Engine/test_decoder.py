import unittest
import torch
from torch.testing import assert_close
from model import Config, RMSNorm, DecoderStack


class TestDecoder(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.x = torch.randn(2, 8, 32)
        self.model = DecoderStack(Config(dim=32, hidden=88, layers=2)).eval()

    def test_norm(self):
        custom = RMSNorm(32, 1e-5)
        ref = torch.nn.RMSNorm(32, eps=1e-5)
        with torch.no_grad():
            custom.weight.normal_()
            ref.weight.copy_(custom.weight)
        assert_close(custom(self.x), ref(self.x))

    def test_shape(self):
        y = self.model(self.x)
        self.assertEqual(y.shape, self.x.shape)
        self.assertTrue(torch.isfinite(y).all())

    def test_causality(self):
        y = self.model(self.x)
        for cut in range(1, 8):
            z = self.x.clone()
            z[:, cut:] *= -1
            other = self.model(z)
            assert_close(y[:, :cut], other[:, :cut])
            self.assertFalse(torch.allclose(y[:, cut:], other[:, cut:]))

    def test_padding_and_backends(self):
        valid = torch.tensor([[0,1,1,0,1,1,1,0], [0]*8], dtype=torch.bool)
        y = self.model(self.x, valid)
        assert_close(y, self.model(self.x, valid, "sdpa"), atol=1e-5, rtol=1e-4)
        self.assertTrue(torch.isfinite(y).all())
        self.assertEqual(y[~valid].abs().max().item(), 0)
        z = self.x.clone()
        z[~valid] = 1000
        assert_close(y, self.model(z, valid))
        # A masked key inside the sequence must receive zero attention.
        _, weights = self.model.layers[0].attention(self.x, valid_tokens=valid,
                                                    return_weights=True)
        self.assertEqual(weights[0, :, 6, 3].abs().max().item(), 0)

    def test_independent_layers(self):
        a, b = self.model.layers
        self.assertIsNot(a.attention.qkv.weight, b.attention.qkv.weight)

    def test_backward(self):
        self.model.train()
        target = torch.randn_like(self.x)
        loss = (self.model(self.x) - target).square().mean()
        loss.backward()
        for name, p in self.model.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all(), name)
            self.assertGreater(p.grad.abs().max().item(), 0, name)

    def test_counts(self):
        for kind, total in [("gelu", 787584), ("swiglu", 803968)]:
            model = DecoderStack(Config(ffn=kind))
            self.assertEqual(sum(p.numel() for p in model.parameters()), total)


if __name__ == "__main__":
    unittest.main()
