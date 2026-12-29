"""Training, whole-scene prediction and evaluation."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .baseline import fit_baseline, predict_baseline
from .config import BANDS, CLASS_NAMES, IGNORE, SITES
from .dataset import TileDataset, class_weights, tile_positions
from .metrics import confusion, format_scores, scores
from .model import UNet
from .scene import load_scene


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def scene_role(name: str) -> str:
    """Scenes you prepare yourself are used for training unless named test_*.

    "<site>__zaid" is another season of <site> and always shares its role, so a
    held-out site stays held out in every season.
    """
    name = name.split("__")[0]
    if name in SITES:
        return SITES[name]["role"]
    return "test" if name.startswith("test_") else "train"


def load_scenes(folder: Path, role: str) -> list[dict]:
    return [load_scene(p) for p in sorted(folder.glob("*.npz")) if scene_role(p.stem) == role]


@torch.no_grad()
def predict_scene(model: nn.Module, image: np.ndarray, device: torch.device,
                  patch: int = 256, overlap: int = 64) -> np.ndarray:
    """Class probabilities (classes, H, W) for a scene of any size.

    The scene is processed in overlapping tiles. Predictions are weakest at tile
    edges, where context is missing, so each tile is weighted towards its centre.
    """
    model.eval()
    _, height, width = image.shape
    pad_h, pad_w = max(patch - height, 0), max(patch - width, 0)
    padded = np.pad(image, ((0, 0), (0, pad_h), (0, pad_w)))
    full_h, full_w = padded.shape[1:]

    ramp = np.minimum(np.arange(1, patch + 1), np.arange(patch, 0, -1)).astype(np.float32)
    window = np.outer(ramp, ramp)

    total = np.zeros((len(CLASS_NAMES), full_h, full_w), dtype=np.float32)
    weight = np.zeros((full_h, full_w), dtype=np.float32)

    def starts(size: int) -> list[int]:
        return sorted(set(range(0, size - patch + 1, patch - overlap)) | {size - patch})

    for y in starts(full_h):
        for x in starts(full_w):
            tile = torch.from_numpy(padded[:, y:y + patch, x:x + patch].copy())[None].to(device)
            probs = model(tile).softmax(dim=1)[0].cpu().numpy()
            total[:, y:y + patch, x:x + patch] += probs * window
            weight[y:y + patch, x:x + patch] += window

    return (total / weight)[:, :height, :width]


def validation_matrix(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    matrix = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=np.int64)
    with torch.no_grad():
        for images, labels in loader:
            predicted = model(images.to(device)).argmax(dim=1).cpu().numpy()
            matrix += confusion(labels.numpy(), predicted)
    return matrix


def train(scenes_dir: Path, run_dir: Path, epochs: int = 30, batch: int = 32,
          patch: int = 64, lr: float = 1e-3, seed: int = 0) -> Path:
    """Train the U-Net and keep the weights with the best validation mean IoU."""
    torch.manual_seed(seed)
    scenes = load_scenes(scenes_dir, "train")
    if not scenes:
        raise SystemExit(f"No training scenes in {scenes_dir}. Run `prepare-demo` or `prepare-liss3` first.")

    train_set = TileDataset(scenes, "train", patch)
    val_set = TileDataset(scenes, "val", patch)
    if not len(train_set) or not len(val_set):
        raise SystemExit("Scenes are too small to split. Each needs at least 3 x 1 blocks of 256 px.")

    device = pick_device()
    train_loader = DataLoader(train_set, batch_size=batch, shuffle=True, drop_last=len(train_set) > batch)
    val_loader = DataLoader(val_set, batch_size=batch)

    weights = class_weights(train_set)
    model = UNet().to(device)
    loss_fn = nn.CrossEntropyLoss(weight=weights.to(device), ignore_index=IGNORE)
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=lr, total_steps=epochs * len(train_loader))

    run_dir.mkdir(parents=True, exist_ok=True)
    best_path = run_dir / "model.pt"
    best, history = -1.0, []
    print(f"{len(scenes)} scenes, {len(train_set)} training tiles, {len(val_set)} validation tiles, on {device}")

    for epoch in range(1, epochs + 1):
        started = time.time()
        model.train()
        total = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimiser.zero_grad()
            loss = loss_fn(model(images), labels)
            loss.backward()
            optimiser.step()
            schedule.step()
            total += loss.item()

        result = scores(validation_matrix(model, val_loader, device))
        history.append({"epoch": epoch, "train_loss": total / len(train_loader),
                        "val_accuracy": result["accuracy"], "val_mean_iou": result["mean_iou"],
                        "val_farmland_iou": result["classes"]["farmland"]["iou"]})
        print(f"epoch {epoch:>3}  loss {history[-1]['train_loss']:.3f}  "
              f"val mIoU {result['mean_iou']:.3f}  farmland IoU {result['classes']['farmland']['iou'] or 0:.3f}  "
              f"({time.time() - started:.0f}s)", flush=True)

        if result["mean_iou"] > best:
            best = result["mean_iou"]
            torch.save({"model": model.state_dict(), "bands": [b[0] for b in BANDS],
                        "classes": list(CLASS_NAMES), "epoch": epoch}, best_path)

    (run_dir / "history.json").write_text(json.dumps(history, indent=2))
    print(f"best validation mIoU {best:.3f}, saved {best_path}")
    return best_path


def load_model(path: Path, device: torch.device) -> UNet:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = UNet().to(device)
    model.load_state_dict(checkpoint["model"])
    return model.eval()


def evaluate(scenes_dir: Path, model_path: Path, patch: int = 64) -> dict:
    """Compare the U-Net with the per-pixel baseline on the same pixels.

    Two questions, reported separately:
      held-out blocks  unseen ground inside the training regions
      held-out sites   regions the model has never seen (the harder test)
    """
    device = pick_device()
    model = load_model(model_path, device)
    train_scenes = load_scenes(scenes_dir, "train")
    test_scenes = load_scenes(scenes_dir, "test")
    if not train_scenes:
        raise SystemExit(f"No training scenes in {scenes_dir}; the baseline needs them.")

    train_set = TileDataset(train_scenes, "train", patch)
    baseline = fit_baseline(train_set, class_weights(train_set))

    groups = {"held-out blocks": [], "held-out sites": [], "held-out sites, other seasons": []}
    for scene in [s for s in train_scenes if "__" not in s["name"]]:
        keep = np.zeros(scene["label"].shape, dtype=bool)
        for y, x in tile_positions(*scene["label"].shape, patch, "val"):
            keep[y:y + patch, x:x + patch] = True
        groups["held-out blocks"].append((scene, np.where(keep, scene["label"], IGNORE)))
    for scene in test_scenes:
        group = "held-out sites, other seasons" if "__" in scene["name"] else "held-out sites"
        groups[group].append((scene, scene["label"]))

    report = {}
    size = (len(CLASS_NAMES), len(CLASS_NAMES))
    for group, items in groups.items():
        if not items:
            continue
        matrices = {"baseline": np.zeros(size, dtype=np.int64), "unet": np.zeros(size, dtype=np.int64)}
        per_scene = {}
        for scene, truth in items:
            unet = predict_scene(model, scene["image"], device).argmax(axis=0)
            matrix = confusion(truth, unet)
            matrices["unet"] += matrix
            matrices["baseline"] += confusion(truth, predict_baseline(baseline, scene["image"]))
            per_scene[scene["name"]] = scores(matrix)

        report[group] = {name: scores(m) for name, m in matrices.items()}
        report[group]["unet_by_scene"] = per_scene
        print(f"\n=== {group} ===")
        print(format_scores("per-pixel baseline", report[group]["baseline"]))
        print(format_scores("U-Net", report[group]["unet"]))
        for name, result in per_scene.items():
            print(f"  {name}: U-Net farmland IoU {result['classes']['farmland']['iou'] or 0:.3f}")

    (model_path.parent / "metrics.json").write_text(json.dumps(report, indent=2))
    return report
