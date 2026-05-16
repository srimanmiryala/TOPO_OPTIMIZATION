from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

def _normalize_target(target: np.ndarray) -> np.ndarray:
    if target.ndim == 2:
        return target[None, ...]
    if target.ndim == 3 and target.shape[0] == 1:
        return target
    raise ValueError(f"Unexpected target shape: {target.shape}")

def _normalize_input(inp: np.ndarray) -> np.ndarray:
    if inp.ndim == 3 and inp.shape[0] == 4:
        return inp
    raise ValueError(f"Unexpected input shape: {inp.shape}")

def load_npz_sample(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    with np.load(path) as data:
        if "inputs" in data and "targets" in data:
            inp = _normalize_input(data["inputs"].astype(np.float32))
            tgt = _normalize_target(data["targets"].astype(np.float32))
            return inp, tgt
        raise ValueError(f"Missing keys in {path.name}. Expected inputs/targets.")

class NpzFolderDataset(Dataset):
    def __init__(self, root: str | Path, cache_size: int = 0) -> None:
        self.root = Path(root)
        self.files = sorted(self.root.glob("*.npz"))
        if not self.files:
            raise FileNotFoundError(f"No .npz files found in {self.root}")
        self.cache_size = max(0, int(cache_size))
        self.cache: OrderedDict[Path, Tuple[np.ndarray, np.ndarray]] = OrderedDict()

    def __len__(self) -> int:
        return len(self.files)

    def _get_cached(self, path: Path) -> Tuple[np.ndarray, np.ndarray]:
        if path in self.cache:
            self.cache.move_to_end(path)
            return self.cache[path]

        sample = load_npz_sample(path)
        if self.cache_size > 0:
            self.cache[path] = sample
            if len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
        return sample

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        path = self.files[idx]
        inp, tgt = self._get_cached(path)
        return torch.from_numpy(inp), torch.from_numpy(tgt)

class NpzArrayDataset(Dataset):
    def __init__(self, path: str | Path) -> None:
        data = np.load(path)
        self.inputs = data["inputs"].astype(np.float32)
        self.targets = data["targets"].astype(np.float32)

    def __len__(self) -> int:
        return self.inputs.shape[0]

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        inp = _normalize_input(self.inputs[idx])
        tgt = _normalize_target(self.targets[idx])
        return torch.from_numpy(inp), torch.from_numpy(tgt)
