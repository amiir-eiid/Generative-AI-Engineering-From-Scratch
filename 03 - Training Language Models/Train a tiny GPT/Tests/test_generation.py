import unittest
import torch
from tiny_gpt import generate, select_next_token as pick

words = ["<PAD>", "<EOS>", "I", "drink", "study", "water", "machine", "learning"]
prompts = torch.tensor([[2, 3], [2, 4]])


class Demo(torch.nn.Module):
    """Fixed transitions make stopping and window sizes easy to verify."""

    def __init__(self):
        super().__init__()
        self.register_buffer("table", torch.tensor([1, 1, 3, 5, 6, 1, 7, 1]))
        self.calls = []

    def forward(self, x):
        self.calls.append(tuple(x.shape))
        return torch.nn.functional.one_hot(self.table[x], len(words)).float()


class Tests(unittest.TestCase):
    def test_batch(self):
        model = Demo()
        ids, lengths = generate(
            model, prompts, context_size=3, eos_id=1, do_sample=False
        )
        self.assertEqual(ids.tolist(), [[2, 3, 5, 1, 0], [2, 4, 6, 7, 1]])
        self.assertEqual(lengths.tolist(), [4, 5])
        self.assertEqual(model.calls, [(2, 2), (2, 3), (1, 3)])
        self.assertTrue(model.training)

    def test_limit(self):
        ids, _ = generate(
            Demo(), prompts, context_size=2, max_new_tokens=1, temperature=0
        )
        self.assertEqual(ids.shape, (2, 3))

    def test_zero(self):
        ids, _ = generate(Demo(), prompts, context_size=1, max_new_tokens=0)
        self.assertTrue(ids.equal(prompts))

    def test_combined(self):
        x = torch.tensor([[0.0, 3.0, 1.0, 4.0], [4.0, 2.0, 3.0, 0.0]])
        self.assertEqual(pick(x, top_k=2, top_p=0.6).tolist(), [[3], [0]])

    def test_crossing(self):
        x = torch.tensor([[0.15, 0.35, 0.50]]).log().repeat(512, 1)
        result = pick(x, top_p=0.75, generator=torch.Generator().manual_seed(8))
        self.assertEqual(set(result.flatten().tolist()), {1, 2})

    def test_seed(self):
        def run():
            return generate(Demo(), prompts, context_size=4, seed=7, max_new_tokens=8)[
                0
            ]

        self.assertTrue(run().equal(run()))

    def test_invalid(self):
        for args in [dict(top_p=0), dict(top_k=9), dict(temperature=-1)]:
            with self.assertRaises(ValueError):
                pick(torch.ones(1, 8), **args)
        with self.assertRaises(ValueError):
            pick(torch.full((1, 8), -torch.inf))


if __name__ == "__main__":
    ids, lengths = generate(Demo(), prompts, context_size=3, eos_id=1, do_sample=False)
    print(ids, lengths)
    for row, length in zip(ids, lengths):
        print(" ".join(words[i] for i in row[:length] if i > 1))
    unittest.main(verbosity=2)
