# -*- coding: utf-8 -*-
import torch
from torch.utils.data import Dataset


class TextBlockDataset(Dataset):
    """
    Tworzy ciągłe bloki tokenów dla CausalLM:
    input_ids:  [x0, x1, ..., x_{L-2}]
    labels:     [x1, x2, ..., x_{L-1}]
    """

    def __init__(self, token_ids, block_size: int = 256):
        self.block_size = block_size
        self.ids = token_ids
        self.n_blocks = max(0, len(self.ids) // block_size)

    def __len__(self):
        return self.n_blocks

    def __getitem__(self, idx):
        start = idx * self.block_size
        end = start + self.block_size
        x = self.ids[start:end]
        input_ids = torch.tensor(x, dtype=torch.long)
        return {"input_ids": input_ids}
