"""Cut scenes into tiles, split them without leakage, and augment them."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from .config import CLASS_NAMES, IGNORE

BLOCK = 256  # side of one split block, in pixels (about 6 km)


def tile_positions(height: int, width: int, patch: int, split: str) -> list[tuple[int, int]]:
    """Top-left corners of the tiles that belong to "train" or "val".

    The scene is divided into BLOCK x BLOCK squares and every fifth square is
    held out. Tiles stay inside their square, so no validation pixel is ever
    also a training pixel. Splitting individual overlapping tiles at random
    would put near-copies on both sides and inflate the score.
    """
    if BLOCK % patch:
        raise ValueError(f"Patch size must divide {BLOCK}.")
    positions = []
    for row in range(height // BLOCK):
        for col in range(width // BLOCK):
            is_val = (2 * row + col) % 5 == 2
            if is_val != (split == "val"):
                continue
            # Training tiles overlap by half; validation tiles do not overlap.
            stride = patch // 2 if split == "train" else patch
            for y in range(0, BLOCK - patch + 1, stride):
                for x in range(0, BLOCK - patch + 1, stride):
                    positions.append((row * BLOCK + y, col * BLOCK + x))
    return positions


class TileDataset(Dataset):
    """(image, label) tiles drawn from several prepared scenes."""

    def __init__(self, scenes: list[dict], split: str, patch: int = 64):
        self.scenes = scenes
        self.patch = patch
        self.augment = split == "train"
        self.index = []
        for i, scene in enumerate(scenes):
            for y, x in tile_positions(*scene["label"].shape, patch, split):
                if (scene["label"][y:y + patch, x:x + patch] != IGNORE).any():
                    self.index.append((i, y, x))

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, item: int):
        i, y, x = self.index[item]
        p = self.patch
        image = self.scenes[i]["image"][:, y:y + p, x:x + p]
        label = self.scenes[i]["label"][y:y + p, x:x + p]

        if self.augment:
            # A field seen from above has no preferred direction, so flips and
            # quarter turns are free extra examples. Labels move with pixels.
            turns = int(torch.randint(4, (1,)))
            image, label = np.rot90(image, turns, (1, 2)), np.rot90(label, turns)
            if torch.rand(1) < 0.5:
                image, label = image[:, :, ::-1], label[:, ::-1]
            # Small gain and offset changes imitate haze and season differences.
            gain = 1 + 0.1 * (torch.rand(4, 1, 1).numpy() - 0.5)
            offset = 0.2 * (torch.rand(4, 1, 1).numpy() - 0.5)
            image = image * gain + offset

        return (torch.from_numpy(np.ascontiguousarray(image, dtype=np.float32)),
                torch.from_numpy(np.ascontiguousarray(label, dtype=np.int64)))


def class_weights(dataset: TileDataset) -> torch.Tensor:
    """Give rare classes more say in the loss.

    Weights follow 1 / sqrt(frequency): gentler than 1 / frequency, which makes
    a model over-predict very rare classes. A class absent from training gets 0.
    """
    counts = np.zeros(len(CLASS_NAMES))
    for i, y, x in dataset.index:
        label = dataset.scenes[i]["label"][y:y + dataset.patch, x:x + dataset.patch]
        counts += np.bincount(label[label != IGNORE], minlength=len(CLASS_NAMES))
    weights = np.where(counts > 0, 1 / np.sqrt(counts / counts.sum() + 1e-12), 0)
    weights /= weights[counts > 0].mean()
    return torch.tensor(weights, dtype=torch.float32)
