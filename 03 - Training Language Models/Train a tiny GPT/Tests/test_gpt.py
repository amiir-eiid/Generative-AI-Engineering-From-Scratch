import unittest, io, math
from dataclasses import asdict
import torch
from torch.nn import functional as F
from tiny_gpt import GPT, GPTConfig
from tiny_gpt import generate


class Checks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.m = GPT(GPTConfig()).eval()
        self.x = torch.randint(8192, (2, 10))

    def test_count(self):
        self.assertEqual(sum(p.numel() for p in self.m.parameters()), 5313024)
        self.assertIs(self.m.lm_head.weight, self.m.embedding.token_embedding.weight)
        self.assertEqual(
            sum(p.numel() for p in GPT(GPTConfig(weight_tying=False)).parameters()),
            7410176,
        )

    def test_init(self):
        for b in self.m.blocks:
            for layer in (b.attention.out_proj, b.ffn.net[2]):
                self.assertAlmostEqual(
                    layer.weight.detach().std().item(),
                    0.02 / math.sqrt(8),
                    delta=0.0003,
                )
            self.assertAlmostEqual(
                b.attention.qkv_proj.weight.detach().std().item(), 0.02, delta=0.0005
            )

    @torch.no_grad()
    def test_forward(self):
        y = self.m(self.x)
        self.assertEqual(y.shape, (2, 10, 8192))
        self.assertTrue(y.isfinite().all())
        torch.testing.assert_close(
            y[:, -1:], self.m(self.x, last_token_only=True), atol=1e-5, rtol=1e-5
        )

    @torch.no_grad()
    def test_causal(self):
        x = self.x.clone()
        x[:, 5:] = (x[:, 5:] + 1) % 8192
        diff = (self.m(x) - self.m(self.x)).abs()
        print(
            "prefix and suffix max differences",
            diff[:, :5].max().item(),
            diff[:, 5:].max().item(),
        )
        self.assertLess(diff[:, :5].max().item(), 1e-5)
        self.assertGreater(diff[:, 5:].max().item(), 0.01)

    @torch.no_grad()
    def test_sdpa(self):
        x = torch.randn(2, 10, 256)
        for b in self.m.blocks:
            a = b.attention
            q, k, v = a.qkv_proj(x).view(2, 10, 3, 4, 64).permute(2, 0, 3, 1, 4)
            ref = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.0)
            ref = a.out_proj(ref.transpose(1, 2).reshape_as(x))
            torch.testing.assert_close(a(x), ref, atol=1e-6, rtol=1e-5)

    def test_grad(self):
        self.m.train()(self.x).square().mean().backward()
        for name, p in self.m.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(p.grad.isfinite().all(), name)
            self.assertGreater(p.grad.norm().item(), 0, name)

    @torch.no_grad()
    def test_reload(self):
        stream = io.BytesIO()
        torch.save(
            dict(config=asdict(self.m.config), state=self.m.state_dict()), stream
        )
        stream.seek(0)
        data = torch.load(stream, weights_only=True, map_location="cpu")
        restored = GPT(GPTConfig(**data["config"])).eval()
        restored.load_state_dict(data["state"])
        torch.testing.assert_close(self.m(self.x), restored(self.x))
        self.assertIs(
            restored.lm_head.weight, restored.embedding.token_embedding.weight
        )

    def test_generation(self):
        def run(fast, sample):
            return generate(
                self.m,
                self.x,
                context_size=12,
                last_token_only=fast,
                do_sample=sample,
                temperature=0.8,
                top_k=50,
                top_p=0.9,
                seed=42,
                max_new_tokens=5,
            )[0]

        self.assertTrue(run(False, False).equal(run(True, False)))
        y = run(True, True)
        self.assertTrue(y.equal(run(True, True)))
        self.assertEqual(y.shape, (2, 15))
        self.assertTrue(y[:, :10].equal(self.x))

    def test_limits(self):
        with self.assertRaises(ValueError):
            self.m(torch.zeros(1, 257, dtype=torch.long))
        with self.assertRaises(TypeError):
            self.m(self.x.float())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    @torch.no_grad()
    def test_cuda(self):
        ref = self.m(self.x)
        torch.testing.assert_close(
            ref, self.m.cuda()(self.x.cuda()).cpu(), atol=0.001, rtol=0.001
        )
