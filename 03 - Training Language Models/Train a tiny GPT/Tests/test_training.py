"""Small CPU tests: updates, accumulation, schedule, and checkpoint resume."""
import contextlib
import io
import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from tiny_gpt import GPT, GPTConfig
from tiny_gpt.training_config import TrainingConfig
from tiny_gpt.optimizer import build_optimizer
from tiny_gpt.scheduler import LearningRateSchedule, calculate_training_steps
from tiny_gpt.trainer import Trainer
from tiny_gpt.checkpoint import save_checkpoint, load_checkpoint
from scripts.train import file_sha256, parse_args


def make_model(dropout=0.0):
    return GPT(GPTConfig(vocab_size=32, context_size=4, d_model=16,
                         n_heads=2, n_layers=1, d_ff=32, dropout=dropout))


def make_dataset():
    x = torch.arange(20).reshape(5, 4)
    y = (x + 1) % 32
    y[0, :2] = -100
    y[4, 0] = -100
    return TensorDataset(x, y)


def make_trainer(config, loader, dropout=0.0):
    model = make_model(dropout)
    optimizer = build_optimizer(model, config)
    schedule = LearningRateSchedule(config, calculate_training_steps(len(loader), config))
    return Trainer(model, optimizer, schedule, config, "cpu")


def train_silently(trainer, loader):
    with contextlib.redirect_stdout(io.StringIO()):
        return trainer.train_epoch(loader)


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(42)

    def test_config(self):
        self.assertEqual(TrainingConfig().effective_batch_size, 8)
        for bad in ({"epochs": 0}, {"max_lr": float("nan")}, {"beta2": 1}):
            with self.assertRaises(ValueError):
                TrainingConfig(**bad)

    def test_schedule(self):
        config = TrainingConfig(epochs=2, accumulation_steps=4, warmup_ratio=0.2)
        self.assertEqual(calculate_training_steps(9, config), 6)
        schedule = LearningRateSchedule(config, 10)
        self.assertAlmostEqual(schedule.get_lr(1), config.max_lr / 2)
        self.assertAlmostEqual(schedule.get_lr(2), config.max_lr)
        self.assertAlmostEqual(schedule.get_lr(10), config.min_lr)
        self.assertGreater(schedule.get_lr(4), schedule.get_lr(8))
        self.assertEqual(LearningRateSchedule(config, 1).get_lr(1), config.max_lr)

    def test_optimizer_groups_and_tied_weights(self):
        model = make_model()
        optimizer = build_optimizer(model, TrainingConfig())
        params = [p for group in optimizer.param_groups for p in group["params"]]
        self.assertEqual(len(params), len({id(p) for p in params}))
        self.assertEqual({id(p) for p in params}, {id(p) for p in model.parameters()})
        self.assertIs(model.lm_head.weight, model.embedding.token_embedding.weight)
        for group in optimizer.param_groups:
            for p in group["params"]:
                self.assertEqual(group["weight_decay"], 0.1 if p.ndim >= 2 else 0.0)

    def test_last_partial_window_and_weight_update(self):
        config = TrainingConfig(epochs=1, micro_batch_size=2, accumulation_steps=2)
        loader = DataLoader(make_dataset(), batch_size=2)
        trainer = make_trainer(config, loader)
        old = trainer.model.embedding.token_embedding.weight.detach().clone()
        metrics = train_silently(trainer, loader)
        self.assertEqual(metrics["updates"], 2)  # 3 batches -> 2 updates
        self.assertEqual(metrics["tokens"], 17)
        self.assertEqual(metrics["epoch"], 1)
        self.assertTrue(math.isfinite(metrics["loss"]))
        self.assertFalse(torch.equal(old, trainer.model.embedding.token_embedding.weight))
        self.assertTrue(all(p.grad is None for p in trainer.model.parameters()))

    def test_accumulation_matches_full_batch(self):
        # Unequal valid-token counts must not change the weighting.
        dataset = make_dataset()
        a = TrainingConfig(epochs=1, micro_batch_size=2, accumulation_steps=3)
        b = replace(a, micro_batch_size=5, accumulation_steps=1)
        small = DataLoader(dataset, batch_size=2)
        full = DataLoader(dataset, batch_size=5)
        accumulated, direct = make_trainer(a, small), make_trainer(b, full)
        direct.model.load_state_dict(accumulated.model.state_dict())
        m1, m2 = train_silently(accumulated, small), train_silently(direct, full)
        self.assertEqual(m1["updates"], m2["updates"])
        self.assertAlmostEqual(m1["loss"], m2["loss"], places=5)
        for p, q in zip(accumulated.model.parameters(), direct.model.parameters()):
            torch.testing.assert_close(p, q, rtol=1e-4, atol=2e-6)

    def test_all_ignored_window_does_not_update(self):
        config = TrainingConfig(epochs=1, accumulation_steps=1)
        x, y = make_dataset().tensors
        y = y.clone()
        y[:] = -100
        loader = DataLoader(TensorDataset(x, y), batch_size=2)
        trainer = make_trainer(config, loader)
        with self.assertRaisesRegex(ValueError, "no valid"):
            train_silently(trainer, loader)
        self.assertEqual(trainer.global_step, 0)

    def test_checkpoint_resume_matches_uninterrupted(self):
        config = TrainingConfig(epochs=2, micro_batch_size=2, accumulation_steps=2)
        generator = torch.Generator().manual_seed(8)
        loader = DataLoader(make_dataset(), batch_size=2, shuffle=True, generator=generator)
        original = make_trainer(config, loader, dropout=0.2)
        train_silently(original, loader)
        signature = {"data_sha256": "synthetic-test"}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "latest.pt"
            save_checkpoint(path, original, generator, signature)
            expected_metrics = train_silently(original, loader)
            # Model initialization below consumes randomness; load must restore it.
            resumed_generator = torch.Generator().manual_seed(999)
            resumed_loader = DataLoader(make_dataset(), batch_size=2, shuffle=True,
                                        generator=resumed_generator)
            resumed = make_trainer(config, resumed_loader, dropout=0.2)
            with self.assertRaisesRegex(ValueError, "data_signature"):
                load_checkpoint(path, resumed, resumed_generator, {})
            load_checkpoint(path, resumed, resumed_generator, signature)
            self.assertEqual(resumed.completed_epochs, 1)
            self.assertEqual(resumed.global_step, 2)
            actual_metrics = train_silently(resumed, resumed_loader)
            self.assertEqual(actual_metrics, expected_metrics)
            for p, q in zip(original.model.parameters(), resumed.model.parameters()):
                torch.testing.assert_close(p, q, rtol=0, atol=0)
            for p, q in zip(original.model.parameters(), resumed.model.parameters()):
                for key in ("step", "exp_avg", "exp_avg_sq"):
                    torch.testing.assert_close(original.optimizer.state[p][key],
                                               resumed.optimizer.state[q][key], rtol=0, atol=0)

    def test_checkpoint_refuses_pending_gradients(self):
        config = TrainingConfig(epochs=1)
        loader = DataLoader(make_dataset(), batch_size=2)
        trainer = make_trainer(config, loader)
        trainer._forward_backward(*next(iter(loader)))
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "gradients"):
                save_checkpoint(Path(tmp) / "latest.pt", trainer, torch.Generator(), {})

    def test_file_signature_and_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "file"
            path.write_bytes(b"abc")
            self.assertEqual(file_sha256(path),
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
            path.write_bytes(b"abd")
            self.assertNotEqual(file_sha256(path),
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
        args = parse_args(["--epochs", "5", "--stop-after", "1", "--resume"])
        self.assertEqual((args.epochs, args.stop_after, args.resume), (5, 1, True))


if __name__ == "__main__":
    unittest.main()
