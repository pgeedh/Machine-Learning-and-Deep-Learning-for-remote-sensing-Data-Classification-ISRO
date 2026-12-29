"""Turn a satellite scene plus a label map into one aligned, ready-to-train file.

A prepared scene is a compressed .npz holding:
  image      float32 (4, H, W)  bands standardised per scene, 0 where invalid
  label      uint8   (H, W)     class index, IGNORE where unknown
  transform  six affine coefficients and `crs`, so predictions can be georeferenced
"""

from __future__ import annotations

import re
import zipfile
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import Affine
from rasterio.warp import Resampling, reproject

from .config import BANDS, IGNORE, WORLDCOVER_TO_CLASS


def standardise(bands: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Give every band zero mean and unit variance over the valid pixels.

    Raw digital numbers depend on the sensor, the sun angle and the product
    level. Removing each scene's mean and spread lets one model read both
    LISS-III and the Sentinel-2 stand-in. The cost: absolute brightness is lost.
    """
    if not valid.any():
        raise ValueError("The scene has no valid pixels.")
    out = np.zeros(bands.shape, dtype=np.float32)
    for i, band in enumerate(bands):
        values = band[valid].astype(np.float32)
        out[i][valid] = (values - values.mean()) / (values.std() + 1e-6)
    return out


def map_worldcover(codes: np.ndarray) -> np.ndarray:
    """Convert WorldCover codes to model class indices."""
    label = np.full(codes.shape, IGNORE, dtype=np.uint8)
    for code, index in WORLDCOVER_TO_CLASS.items():
        label[codes == code] = index
    return label


def warp_labels(label_paths: list[Path], transform: Affine, crs, shape: tuple[int, int]) -> np.ndarray:
    """Resample WorldCover tiles onto the image grid.

    Mode resampling gives each image pixel the most common class among the
    finer label pixels inside it, so classes are never averaged.
    """
    codes = np.zeros(shape, dtype=np.uint8)
    for path in label_paths:
        with rasterio.open(path) as src:
            part = np.zeros(shape, dtype=np.uint8)
            reproject(
                source=rasterio.band(src, 1),
                destination=part,
                dst_transform=transform,
                dst_crs=crs,
                dst_nodata=0,
                resampling=Resampling.mode,
            )
        codes = np.where(part != 0, part, codes)
    return map_worldcover(codes)


def find_liss3_bands(folder: Path) -> list[Path]:
    """Locate BAND2..BAND5 GeoTIFFs anywhere inside a LISS-III product folder."""
    found = []
    for band_name, _, _ in BANDS:
        number = band_name[-1]
        pattern = re.compile(rf"(^|[_\-])band[_\-]?{number}\.tiff?$", re.IGNORECASE)
        matches = sorted(p for p in folder.rglob("*") if pattern.search(p.name))
        if len(matches) != 1:
            raise FileNotFoundError(
                f"Expected exactly one {band_name} GeoTIFF under {folder}, found {len(matches)}."
            )
        found.append(matches[0])
    return found


def read_liss3(product: Path) -> tuple[np.ndarray, np.ndarray, Affine, object]:
    """Read a LISS-III product (folder or .zip) as (bands, valid, transform, crs)."""
    if product.suffix.lower() == ".zip":
        target = product.with_suffix("")
        with zipfile.ZipFile(product) as archive:
            archive.extractall(target)
        product = target

    arrays, grid = [], None
    for path in find_liss3_bands(product):
        with rasterio.open(path) as src:
            this_grid = (src.transform, src.crs, src.shape)
            if grid is None:
                grid = this_grid
            elif this_grid != grid:
                raise ValueError(f"{path.name} is not on the same grid as the other bands.")
            arrays.append(src.read(1))

    bands = np.stack(arrays)
    transform, crs, _ = grid
    if crs is None:
        raise ValueError("The band files carry no map projection, so labels cannot be aligned.")
    valid = (bands > 0).all(axis=0)  # zero is the fill value outside the swath
    return bands, valid, transform, crs


def save_scene(path: Path, bands: np.ndarray, valid: np.ndarray, label: np.ndarray,
               transform: Affine, crs) -> None:
    """Standardise the bands and write the prepared scene."""
    label = np.where(valid, label, IGNORE).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        image=standardise(bands, valid),
        label=label,
        transform=np.array(transform[:6]),
        crs=str(crs),
    )


def load_scene(path: Path) -> dict:
    with np.load(path) as data:
        return {
            "name": path.stem,
            "image": data["image"],
            "label": data["label"],
            "transform": Affine(*data["transform"]),
            "crs": str(data["crs"]),
        }
