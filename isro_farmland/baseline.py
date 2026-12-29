"""The simplest learned model: classify each pixel from its four bands alone.

It is one linear layer (logistic regression). If the U-Net cannot clearly beat
it, the extra complexity and the spatial context are not earning their place.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .config import BANDS, CLASS_NAMES, IGNORE
from .dataset import TileDataset


def sample_pixels(dataset: TileDataset, per_tile: int = 64, seed: int = 0):
    """Random labelled pixels from the training tiles only."""
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    p = dataset.patch
    for i, y, x in dataset.index:
        scene = dataset.scenes[i]
        image = scene["image"][:, y:y + p, x:x + p].reshape(len(BANDS), -1)
        label = scene["label"][y:y + p, x:x + p].ravel()
        known = np.flatnonzero(label != IGNORE)
        pick = rng.choice(known, size=min(per_tile, len(known)), replace=False)
        xs.append(image[:, pick].T)
        ys.append(label[pick])
    return (torch.from_numpy(np.concatenate(xs)),
            torch.from_numpy(np.concatenate(ys).astype(np.int64)))


def fit_baseline(dataset: TileDataset, weights: torch.Tensor, epochs: int = 200) -> nn.Module:
    x, y = sample_pixels(dataset)
    model = nn.Linear(len(BANDS), len(CLASS_NAMES))
    optimiser = torch.optim.Adam(model.parameters(), lr=0.05)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    for _ in range(epochs):
        optimiser.zero_grad()
        loss_fn(model(x), y).backward()
        optimiser.step()
    return model.eval()


@torch.no_grad()
def predict_baseline(model: nn.Linear, image: np.ndarray) -> np.ndarray:
    pixels = torch.from_numpy(image.reshape(len(BANDS), -1).T)
    return model(pixels).argmax(dim=1).numpy().reshape(image.shape[1:]).astype(np.uint8)
