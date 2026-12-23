import tempfile
import unittest
from pathlib import Path

import torch

from tiny_gpt import GPT, GPTConfig
from tiny_gpt.checkpoint import load_checkpoint, save_checkpoint, verify_best_checkpoint
from tiny_gpt.early_stopping import EarlyStopping
from tiny_gpt.optimizer import build_optimizer
from tiny_gpt.scheduler import LearningRateSchedule
from tiny_gpt.trainer import Trainer
from tiny_gpt.training_config import TrainingConfig


class TestEarlyStoppingCheckpoint(unittest.TestCase):
    def make_trainer(self):
        model = GPT(GPTConfig(vocab_size=32, context_size=4, d_model=16,
                              n_heads=4, n_layers=1, d_ff=64, dropout=0.0))
        config = TrainingConfig(epochs=5)
        optimizer = build_optimizer(model, config)
        schedule = LearningRateSchedule(config, 5)
        trainer = Trainer(model, optimizer, schedule, config, torch.device("cpu"))
        generator = torch.Generator().manual_seed(42)
        return trainer, generator

    def test_resume_and_best_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            latest, best = (Path(directory) / name for name in ("latest.pt", "best.pt"))
            trainer, generator = self.make_trainer()
            stopper = EarlyStopping(2)
            signature = {"test": "data"}
            for epoch, loss in enumerate((5.0, 4.0, 4.5), start=1):
                trainer.completed_epochs = epoch
                trainer.global_step = epoch
                if stopper.step(loss, epoch):
                    save_checkpoint(best, trainer, generator, signature,
                                    early_stopping=stopper)
                save_checkpoint(latest, trainer, generator, signature,
                                early_stopping=stopper)

            restored, generator2 = self.make_trainer()
            restored_stopper = EarlyStopping(2)
            load_checkpoint(latest, restored, generator2, signature,
                            early_stopping=restored_stopper)
            verify_best_checkpoint(best, restored, signature, restored_stopper)
            self.assertEqual(restored.completed_epochs, 3)
            self.assertEqual(restored_stopper.best_epoch, 2)
            self.assertEqual(restored_stopper.bad_epochs, 1)
            restored_stopper.step(4.6, 4)
            self.assertTrue(restored_stopper.should_stop)

            wrong_stopper = EarlyStopping(2)
            with self.assertRaises(ValueError):
                verify_best_checkpoint(best, restored, signature, wrong_stopper)

    def test_old_checkpoint_cannot_resume_with_early_stopping(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "old.pt"
            trainer, generator = self.make_trainer()
            save_checkpoint(path, trainer, generator, {"test": "data"})
            with self.assertRaisesRegex(ValueError, "lacks early stopping"):
                load_checkpoint(path, trainer, generator, {"test": "data"},
                                early_stopping=EarlyStopping())


if __name__ == "__main__":
    unittest.main()
