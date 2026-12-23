
"""Memory-mapped next-token prediction dataset."""

from pathlib import Path

import numpy as np
import torch

from torch.utils.data import Dataset


class LanguageModelDataset(Dataset):
    """Read little-endian uint16 IDs."""

    def __init__(
        self,
        path: str | Path,
        context_size: int,
        stride: int | None = None
    ):

        if type(context_size) is not int or context_size < 1:
            raise ValueError(
                "context_size must be a positive integer"
            )

        self.path = Path(path)
        self.context_size = context_size
        self.stride = context_size if stride is None else stride

        if type(self.stride) is not int or self.stride < 1:
            raise ValueError(
                "stride must be a positive integer"
            )

        size = self.path.stat().st_size

        if size % 2:
            raise ValueError(
                "Invalid uint16 token file: odd byte count"
            )

        count = size // 2

        if count < context_size + 1:
            raise ValueError(
                f"Need at least {context_size + 1} tokens; "
                f"found {count}"
            )

        self.tokens = np.memmap(
            self.path,
            dtype="<u2",
            mode="r"
        )

        self._length = (
            1 + (count - context_size - 1) // self.stride
        )

    def __len__(self):

        return self._length

    def __getitem__(self, index):

        if index < 0 or index >= len(self):
            raise IndexError(index)

        if self.tokens is None:
            raise RuntimeError("Dataset is closed")

        start = index * self.stride

        ids = np.array(
            self.tokens[
                start:start + self.context_size + 1
            ],
            dtype=np.int64
        )

        x = torch.from_numpy(ids[:-1].copy())
        y = torch.from_numpy(ids[1:].copy())

        return x, y

    def close(self):

        self.tokens = None

    def __enter__(self):

        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback
    ):

        self.close()
