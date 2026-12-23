import csv
import math
import tempfile
import unittest
from pathlib import Path

from tiny_gpt.metrics import FIELDS, validate_history, write_metrics


def example(epoch=1, loss=3.0, improved=True, bad=0):
    return {
        "epoch": epoch, "precision": "bf16", "train_loss": 2.5,
        "val_loss": loss, "val_perplexity": math.exp(loss),
        "train_tokens": 512, "val_tokens": 256, "updates": 1,
        "global_step": epoch, "training_seconds": 2.0,
        "tokens_per_second": 256.0, "peak_allocated_mib": 100.0,
        "peak_reserved_mib": 120.0, "is_best": improved, "bad_epochs": bad,
    }


class TestMetrics(unittest.TestCase):
    def test_csv_rebuild_has_no_duplicates(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "metrics.csv"
            history = [example()]
            write_metrics(path, history)
            write_metrics(path, history)
            history.append(example(2, 3.1, False, 1))
            write_metrics(path, history)
            with path.open(newline="", encoding="utf-8") as stream:
                reader = csv.DictReader(stream)
                self.assertEqual(tuple(reader.fieldnames), FIELDS)
                self.assertEqual([int(row["epoch"]) for row in reader], [1, 2])

    def test_missing_epoch(self):
        with self.assertRaises(ValueError):
            validate_history([example(2)], 2)

    def test_inconsistent_best(self):
        with self.assertRaises(ValueError):
            validate_history([example(), example(2, 3.1)], 2)

    def test_cpu_metrics(self):
        row = example()
        row["peak_allocated_mib"] = row["peak_reserved_mib"] = None
        validate_history([row], 1)

    def test_inconsistent_steps(self):
        row = example()
        row["global_step"] = 3
        with self.assertRaises(ValueError):
            validate_history([row], 1)


if __name__ == "__main__":
    unittest.main()
