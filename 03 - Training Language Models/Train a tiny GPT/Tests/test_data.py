
import tempfile
import unittest

from pathlib import Path

import numpy as np
import torch

from tiny_gpt.lm_data import LanguageModelDataset
from scripts.prepare_data import prepare_data


class TestLanguageModelDataset(unittest.TestCase):

    def test_shift_and_windows(self):

        with tempfile.TemporaryDirectory() as directory:

            path = Path(directory) / "ids.bin"

            np.arange(11, dtype="<u2").tofile(path)

            with LanguageModelDataset(path, 4) as dataset:

                self.assertEqual(len(dataset), 2)

                self.assertEqual(
                    dataset.tokens.dtype,
                    np.dtype("<u2")
                )

                x, y = dataset[1]

                self.assertEqual(x.dtype, torch.long)

                self.assertEqual(
                    x.tolist(),
                    [4, 5, 6, 7]
                )

                self.assertEqual(
                    y.tolist(),
                    [5, 6, 7, 8]
                )

                with self.assertRaises(IndexError):
                    dataset[2]

            with LanguageModelDataset(
                path,
                4,
                stride=1
            ) as dataset:

                self.assertEqual(len(dataset), 7)

    def test_invalid_file(self):

        with tempfile.TemporaryDirectory() as directory:

            path = Path(directory) / "ids.bin"

            path.write_bytes(b"\x00")

            with self.assertRaises(ValueError):

                LanguageModelDataset(path, 4)

            path.write_bytes(b"\x00\x00")

            with self.assertRaises(ValueError):

                LanguageModelDataset(path, 4)


class TestPreparation(unittest.TestCase):

    def test_pipeline(self):

        from tokenizers import Tokenizer

        with tempfile.TemporaryDirectory() as directory:

            root = Path(directory)

            source = root / "text.txt"

            source.write_text(
                "Hello world! مرحبا بالعالم.\n" * 100,
                encoding="utf-8"
            )

            destination = root / "processed"

            metadata = prepare_data(
                source,
                destination,
                vocab_size=300,
                val_fraction=0.2,
                context_size=8
            )

            tokenizer = Tokenizer.from_file(
                str(destination / "tokenizer.json")
            )

            self.assertEqual(
                tokenizer.decode(
                    tokenizer.encode("مرحبا").ids
                ),
                "مرحبا"
            )

            for split in ("train", "val"):

                with LanguageModelDataset(
                    destination / f"{split}.bin",
                    8
                ) as dataset:

                    self.assertEqual(
                        len(dataset.tokens),
                        metadata[f"{split}_tokens"]
                    )

                    self.assertEqual(
                        int(dataset.tokens[-1]),
                        metadata["eos_id"]
                    )

                    self.assertLess(
                        int(dataset.tokens.max()),
                        tokenizer.get_vocab_size()
                    )

            with self.assertRaises(FileExistsError):

                prepare_data(
                    source,
                    destination,
                    context_size=8
                )


if __name__ == "__main__":

    unittest.main()
