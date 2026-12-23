import unittest

from tiny_gpt.early_stopping import EarlyStopping


class TestEarlyStopping(unittest.TestCase):
    def test_first_epoch_and_improvement(self):
        stopper = EarlyStopping()
        self.assertTrue(stopper.step(5.0, 1))
        self.assertTrue(stopper.step(4.0, 2))
        self.assertEqual(stopper.best_epoch, 2)
        self.assertEqual(stopper.best_val_loss, 4.0)
        self.assertEqual(stopper.bad_epochs, 0)

    def test_patience_and_tie(self):
        stopper = EarlyStopping(2)
        stopper.step(4.0, 1)
        self.assertFalse(stopper.step(4.0, 2))
        self.assertFalse(stopper.should_stop)
        self.assertFalse(stopper.step(4.2, 3))
        self.assertTrue(stopper.should_stop)
        self.assertEqual(stopper.best_epoch, 1)
        with self.assertRaises(RuntimeError):
            stopper.step(3.0, 4)

    def test_improvement_resets_counter(self):
        stopper = EarlyStopping(2)
        stopper.step(4.0, 1)
        stopper.step(4.2, 2)
        stopper.step(3.8, 3)
        self.assertEqual(stopper.bad_epochs, 0)
        self.assertFalse(stopper.should_stop)

    def test_resume_preserves_counter(self):
        original = EarlyStopping(2)
        original.step(4.0, 1)
        original.step(4.1, 2)
        restored = EarlyStopping(2)
        restored.load_state_dict(original.state_dict())
        self.assertEqual(restored.state_dict(), original.state_dict())
        restored.step(4.2, 3)
        self.assertTrue(restored.should_stop)
        self.assertEqual(restored.best_epoch, 1)

    def test_restore_stopped_state(self):
        stopper = EarlyStopping(1)
        stopper.step(4.0, 1)
        stopper.step(5.0, 2)
        restored = EarlyStopping(1)
        restored.load_state_dict(stopper.state_dict())
        self.assertTrue(restored.should_stop)

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            EarlyStopping(0)
        stopper = EarlyStopping()
        for loss in [float("nan"), float("inf"), -1.0]:
            with self.assertRaises(ValueError):
                stopper.step(loss, 1)
        with self.assertRaises(ValueError):
            stopper.step(4.0, 2)

    def test_invalid_restore(self):
        stopper = EarlyStopping(2)
        stopper.step(4.0, 1)
        with self.assertRaises(ValueError):
            EarlyStopping(3).load_state_dict(stopper.state_dict())
        corrupt = stopper.state_dict()
        corrupt["bad_epochs"] = 1
        with self.assertRaises(ValueError):
            EarlyStopping(2).load_state_dict(corrupt)


if __name__ == "__main__":
    unittest.main()
