"""Fetch open data: WorldCover labels and the Sentinel-2 stand-in imagery.

ISRO imagery is not downloaded here. Bhoonidhi requires your own login; see
docs/01-data.md.
"""

from __future__ import annotations

import json
import math
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.errors import WindowError
from rasterio.transform import array_bounds, from_origin
from rasterio.warp import reproject, transform_bounds
from rasterio.windows import Window, from_bounds

from .config import BANDS, PIXEL_SIZE_M, SITES
from .scene import save_scene, warp_labels

STAC_SEARCH = "https://earth-search.aws.element84.com/v1/search"
WORLDCOVER_URL = (
    "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
    "ESA_WorldCover_10m_2021_v200_{tile}_Map.tif"
)


def worldcover_tiles(bbox: tuple[float, float, float, float]) -> list[str]:
    """Names of the 3x3 degree WorldCover tiles that cover a lon/lat box."""
    west, south, east, north = bbox
    lats = range(math.floor(south / 3) * 3, math.floor(north / 3) * 3 + 3, 3)
    lons = range(math.floor(west / 3) * 3, math.floor(east / 3) * 3 + 3, 3)
    return [
        f"{'N' if lat >= 0 else 'S'}{abs(lat):02d}{'E' if lon >= 0 else 'W'}{abs(lon):03d}"
        for lat in lats
        for lon in lons
    ]


def fetch_worldcover(bbox, folder: Path) -> list[Path]:
    """Download the WorldCover tiles for a box (about 100 MB each), once."""
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for tile in worldcover_tiles(bbox):
        path = folder / f"WorldCover_{tile}.tif"
        if not path.exists():
            print(f"  downloading labels {tile}", flush=True)
            partial = path.with_suffix(".part")
            urllib.request.urlretrieve(WORLDCOVER_URL.format(tile=tile), partial)
            partial.rename(path)
        paths.append(path)
    return paths


def search_sentinel2(bbox, dates: str = "2021-01-15T00:00:00Z/2021-03-15T23:59:59Z") -> list[dict]:
    """Low-cloud Sentinel-2 scenes over a box, clearest first.

    The default window is the 2021 rabi (winter) crop season, matching the
    year of the WorldCover labels.
    """
    body = {
        "collections": ["sentinel-2-l2a"],
        "bbox": list(bbox),
        "datetime": dates,
        "query": {"eo:cloud_cover": {"lt": 10}},
        "limit": 100,
    }
    request = urllib.request.Request(
        STAC_SEARCH, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        items = json.load(response)["features"]
    return sorted(items, key=lambda item: item["properties"]["eo:cloud_cover"])


def liss3_grid(bbox, epsg: int):
    """A north-up grid with LISS-III pixel size covering the box in a UTM zone."""
    left, bottom, right, top = transform_bounds("EPSG:4326", f"EPSG:{epsg}", *bbox)
    width = int((right - left) // PIXEL_SIZE_M)
    height = int((top - bottom) // PIXEL_SIZE_M)
    return from_origin(left, top, PIXEL_SIZE_M, PIXEL_SIZE_M), CRS.from_epsg(epsg), (height, width)


def read_on_grid(url: str, transform, crs, shape, resampling=Resampling.average) -> np.ndarray:
    """Read only the part of a remote GeoTIFF that falls on our grid.

    The window is fetched in one request at its native resolution, then averaged
    onto the grid in memory. Letting GDAL resample over the network instead
    costs thousands of small requests.
    """
    bounds = array_bounds(*shape, transform)
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES",
                      GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="2"):
        with rasterio.open(url) as src:
            window = from_bounds(*transform_bounds(crs, src.crs, *bounds), transform=src.transform)
            window = window.round_offsets().round_lengths()
            try:
                window = window.intersection(Window(0, 0, src.width, src.height))
            except WindowError:  # this tile does not touch the box at all
                return np.zeros(shape, dtype=src.dtypes[0])
            native = src.read(1, window=window)
            native_transform, native_crs = src.window_transform(window), src.crs

    out = np.zeros(shape, dtype=native.dtype)
    reproject(native, out, src_transform=native_transform, src_crs=native_crs,
              dst_transform=transform, dst_crs=crs, src_nodata=0, dst_nodata=0,
              resampling=resampling)
    return out


def acquisitions(items: list[dict]) -> list[list[dict]]:
    """Group tiles photographed on the same day, clearest day first.

    A site on a tile boundary is only complete when the neighbouring tiles of
    one satellite pass are mosaicked together.
    """
    days: dict = {}
    for item in items:
        days.setdefault(item["properties"]["datetime"][:10], []).append(item)
    return sorted(days.values(),
                  key=lambda day: np.mean([i["properties"]["eo:cloud_cover"] for i in day]))


def utm_epsg(bbox) -> int:
    lon, lat = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
    return (32600 if lat >= 0 else 32700) + int((lon + 180) // 6) + 1


def has_offset(red_dn: np.ndarray, item: dict) -> bool:
    """Whether a tile's digital numbers still carry the +1000 offset.

    Products from processing baseline 04.00 were issued with the offset. Earth
    Search removes it from most and records that in a flag, but some items are
    flagged "not removed" although their pixels have been corrected. So the
    pixels get the final word: with the offset present, not even the darkest
    red pixels can be far below 1000.
    """
    props = item["properties"]
    if props.get("earthsearch:boa_offset_applied", False):
        return False
    if float(props.get("s2:processing_baseline", "0")) < 4.0:
        return False
    valid = red_dn[red_dn > 0]
    return bool(valid.size) and float(np.percentile(valid, 1)) >= 900


def to_reflectance(dn: np.ndarray, offset: bool) -> np.ndarray:
    """Surface reflectance from digital numbers; 0 stays 0 (no data).

    Getting the offset wrong would look like a change in the land between years.
    """
    reflectance = dn.astype(np.float32) * 1e-4 - (0.1 if offset else 0.0)
    return np.where(dn > 0, np.clip(reflectance, 1e-4, None), 0.0).astype(np.float32)


def read_day(day: list[dict], assets: list[str], transform, crs, shape) -> dict:
    """Mosaic the tiles of one day. Returns {asset: array}; 0 means no data."""
    def one(job):
        item, asset = job
        is_mask = asset == "scl"
        return read_on_grid(item["assets"][asset]["href"], transform, crs, shape,
                            Resampling.nearest if is_mask else Resampling.average)

    out = {asset: np.zeros(shape, dtype=np.uint8 if asset == "scl" else np.float32) for asset in assets}
    jobs = [(item, asset) for item in day for asset in assets]
    with ThreadPoolExecutor(max_workers=8) as pool:
        raw = dict(zip([(item["id"], asset) for item, asset in jobs], pool.map(one, jobs)))
    for item in day:
        offset = has_offset(raw[item["id"], "red"], item)
        for asset in assets:
            part = raw[item["id"], asset]
            if asset != "scl":
                part = to_reflectance(part, offset)
            out[asset] = np.where(out[asset] == 0, part, out[asset])
    return out


def prepare_sentinel_site(name: str, data_dir: Path) -> Path:
    """Build one prepared scene for a named site from open data."""
    out = data_dir / "scenes" / f"{name}.npz"
    if out.exists():
        print(f"{name}: already prepared")
        return out

    bbox = SITES[name]["bbox"]
    print(f"{name}: searching imagery", flush=True)
    transform, crs, shape = liss3_grid(bbox, utm_epsg(bbox))
    assets = [asset for _, _, asset in BANDS]
    for day in acquisitions(search_sentinel2(bbox)):
        date = day[0]["properties"]["datetime"][:10]
        layers = read_day(day, assets, transform, crs, shape)
        bands = np.stack([layers[asset] for asset in assets])
        valid = (bands > 0).all(axis=0)
        if valid.mean() > 0.98:  # a partial pass may miss part of the box
            break
        print(f"  {date} covers only {valid.mean():.0%}, trying another day", flush=True)
    else:
        raise RuntimeError(f"No clear Sentinel-2 day covers {name}.")

    labels = warp_labels(fetch_worldcover(bbox, data_dir / "worldcover"), transform, crs, shape)
    save_scene(out, bands, valid, labels, transform, crs)
    print(f"{name}: {date} -> {out} ({shape[1]} x {shape[0]} px)")
    return out


def prepare_season_site(name: str, season: str, data_dir: Path, year: int = 2021) -> Path:
    """Add another season of a site, paired with the same annual labels.

    WorldCover describes the whole year, so a field that is cropland in winter
    is still labelled cropland when it lies bare in summer. Training on these
    scenes teaches the model to recognise farmland all year round.
    """
    from .seasons import SEASONS, season_composite  # seasons builds on this module

    out = data_dir / "scenes" / f"{name}__{season}.npz"
    if out.exists():
        print(f"{name} {season}: already prepared")
        return out

    first, last = next((a, b) for label, a, b in SEASONS if label.startswith(season))
    bbox = SITES[name]["bbox"]
    transform, crs, shape = liss3_grid(bbox, utm_epsg(bbox))
    bands, _, seen, dates = season_composite(bbox, year, first, last, (transform, crs, shape))
    if seen.mean() < 0.5:
        print(f"{name} {season}: only {seen.mean():.0%} cloud free, skipped")
        return out

    labels = warp_labels(fetch_worldcover(bbox, data_dir / "worldcover"), transform, crs, shape)
    save_scene(out, bands, seen, labels, transform, crs)
    print(f"{name} {season}: {' '.join(dates)} -> {out}", flush=True)
    return out
