"""Write a prediction as a GeoTIFF, a side-by-side picture and a farmland area."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio
from PIL import Image

from .config import CLASS_COLOURS, CLASS_NAMES, FARMLAND, IGNORE


def colour_map(classes: np.ndarray) -> np.ndarray:
    rgb = np.zeros((*classes.shape, 3), dtype=np.uint8)
    for index, colour in enumerate(CLASS_COLOURS):
        rgb[classes == index] = colour
    return rgb


def false_colour(image: np.ndarray) -> np.ndarray:
    """NIR, red, green shown as red, green, blue: healthy crops appear bright red."""
    stack = np.stack([image[2], image[1], image[0]], axis=-1)
    return (np.clip((stack + 2) / 4, 0, 1) * 255).astype(np.uint8)


def export(scene: dict, probabilities: np.ndarray, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    valid = (scene["image"] != 0).any(axis=0)
    classes = np.where(valid, probabilities.argmax(axis=0), IGNORE).astype(np.uint8)

    transform = scene["transform"]
    tif = out_dir / f"{scene['name']}_classes.tif"
    with rasterio.open(tif, "w", driver="GTiff", height=classes.shape[0], width=classes.shape[1],
                       count=1, dtype="uint8", crs=scene["crs"], transform=transform,
                       nodata=IGNORE, compress="deflate") as dst:
        dst.write(classes, 1)
        dst.write_colormap(1, {i: c for i, c in enumerate(CLASS_COLOURS)})

    # Panels, left to right: input, model output, reference labels (if any).
    panels = [false_colour(scene["image"]), colour_map(classes)]
    if (scene["label"] != IGNORE).any():
        panels.append(colour_map(scene["label"]))
    gap = np.full((classes.shape[0], 8, 3), 255, dtype=np.uint8)
    joined = [part for panel in panels for part in (panel, gap)][:-1]
    png = out_dir / f"{scene['name']}_preview.png"
    Image.fromarray(np.concatenate(joined, axis=1)).save(png)

    # Pixel counting gives an estimate of area, not a survey measurement.
    hectares = abs(transform.a * transform.e) / 10_000
    areas = {name: float((classes == i).sum() * hectares) for i, name in enumerate(CLASS_NAMES)}
    total = sum(areas.values())
    print(f"{scene['name']}: farmland {areas[CLASS_NAMES[FARMLAND]]:,.0f} ha "
          f"({areas[CLASS_NAMES[FARMLAND]] / max(total, 1):.0%} of mapped area)")
    print(f"  map     {tif}\n  preview {png}")
    return areas
