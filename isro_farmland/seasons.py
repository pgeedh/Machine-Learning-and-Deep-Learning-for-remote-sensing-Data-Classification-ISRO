"""How green is the farmland in each season of each year?

What this measures: crop vigour, via NDVI = (NIR - red) / (NIR + red), and how
often a field carries a crop. What it does not measure: soil fertility. A green
field may be fertile, or heavily fertilised and irrigated; a bare one may be
rich soil left fallow. Fertility claims need soil tests from the same fields.

The farmland mask comes from the deep learning model, applied to the winter
2021 scene it was built for, and is held fixed. Every season is then measured
on the same pixels, so changes reflect the land and not a shifting mask.
"""

from __future__ import annotations

import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from .config import BANDS, FARMLAND, SITES
from .download import acquisitions, liss3_grid, read_day, search_sentinel2, utm_epsg
from .scene import load_scene, standardise

# (name, first day, last day). Indian crop calendar, placed late in each season
# when the crop is standing and, for kharif, after most monsoon cloud.
SEASONS = (
    ("rabi (winter)", "01-15", "03-05"),
    ("zaid (summer)", "04-15", "05-31"),
    ("kharif (monsoon)", "09-15", "10-31"),
)
GREEN_NDVI = 0.4  # above this a pixel is counted as carrying an active crop
CLOUDY_SCL = (0, 1, 3, 8, 9, 10, 11)  # no data, defective, shadow, cloud, cirrus, snow


def ndvi(red: np.ndarray, nir: np.ndarray) -> np.ndarray:
    return (nir - red) / (nir + red + 1e-6)


def season_composite(bbox, year: int, first: str, last: str, grid, dates_per_season: int = 2):
    """The greenest cloud-free view of each pixel over the clearest days.

    Returns (bands, ndvi, seen, dates). `seen` is False where every chosen day
    was cloudy, so those pixels are left out of the statistics.
    """
    transform, crs, shape = grid
    items = search_sentinel2(bbox, f"{year}-{first}T00:00:00Z/{year}-{last}T23:59:59Z")
    assets = [asset for _, _, asset in BANDS] + ["scl"]
    best = np.full(shape, -np.inf, dtype=np.float32)
    bands = np.zeros((len(BANDS), *shape), dtype=np.float32)
    dates = []
    for day in acquisitions(items):
        layers = read_day(day, assets, transform, crs, shape)
        stack = np.stack([layers[asset] for _, _, asset in BANDS])
        clear = (stack > 0).all(axis=0) & ~np.isin(layers["scl"], CLOUDY_SCL)
        if clear.mean() < 0.3:
            continue
        value = ndvi(layers["red"], layers["nir"])
        take = clear & (value > best)
        best[take] = value[take]
        bands[:, take] = stack[:, take]
        dates.append(day[0]["properties"]["datetime"][:10])
        if len(dates) == dates_per_season:
            break
    seen = np.isfinite(best)
    return bands, np.where(seen, best, 0), seen, dates


def analyse_site(name: str, years: list[int], data_dir: Path, model_path: Path, out_dir: Path) -> list[dict]:
    from .engine import load_model, pick_device, predict_scene

    scene_path = data_dir / "scenes" / f"{name}.npz"
    if not scene_path.exists():
        raise SystemExit(f"{scene_path} is missing. Run `prepare-demo --sites {name}` first.")

    device = pick_device()
    model = load_model(model_path, device)
    scene = load_scene(scene_path)
    farmland = predict_scene(model, scene["image"], device).argmax(axis=0) == FARMLAND
    bbox = SITES[name]["bbox"]
    grid = liss3_grid(bbox, utm_epsg(bbox))

    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    green_count = np.zeros(farmland.shape, dtype=np.float32)
    seen_count = np.zeros(farmland.shape, dtype=np.float32)
    jobs = [(year, season, first, last) for year in years for season, first, last in SEASONS]
    # Downloads dominate the run time, so fetch several seasons at once.
    with ThreadPoolExecutor(max_workers=4) as pool:
        composites = pool.map(lambda job: season_composite(bbox, job[0], job[2], job[3], grid), jobs)
        for (year, season, _, _), (bands, value, seen, dates) in zip(jobs, composites):
            mask = farmland & seen
            if mask.sum() < 0.5 * farmland.sum():
                print(f"  {name} {year} {season}: too cloudy, skipped", flush=True)
                continue
            # How much does the model still call farmland in this season?
            predicted = predict_scene(model, standardise(bands, seen), device).argmax(axis=0)
            row = {
                "site": name,
                "year": year,
                "season": season,
                "dates": " ".join(dates),
                "clear_farmland_fraction": round(float(mask.sum() / farmland.sum()), 3),
                "median_ndvi": round(float(np.median(value[mask])), 3),
                "cropped_fraction": round(float((value[mask] > GREEN_NDVI).mean()), 3),
                "model_still_says_farmland": round(float((predicted[mask] == FARMLAND).mean()), 3),
            }
            rows.append(row)
            green_count += (value > GREEN_NDVI) & seen
            seen_count += seen
            print(f"  {name} {year} {season:<17} NDVI {row['median_ndvi']:.2f}  "
                  f"cropped {row['cropped_fraction']:.0%}  "
                  f"model agrees {row['model_still_says_farmland']:.0%}", flush=True)

    save_intensity_map(green_count / np.maximum(seen_count, 1), farmland, out_dir / f"{name}_cropping_intensity.png")
    return rows


def save_intensity_map(share: np.ndarray, farmland: np.ndarray, path: Path) -> None:
    """Brown = rarely green, dark green = green in most observed seasons."""
    stops = np.array([0.0, 0.5, 1.0])
    colours = np.array([(150, 90, 40), (230, 220, 130), (20, 110, 40)])
    rgb = np.stack([np.interp(share, stops, colours[:, c]) for c in range(3)], axis=-1)
    rgb[~farmland] = 225  # not farmland
    Image.fromarray(rgb.astype(np.uint8)).save(path)


def run(sites: list[str], years: list[int], data_dir: Path, model_path: Path, out_dir: Path) -> None:
    rows = []
    for name in sites:
        rows += analyse_site(name, years, data_dir, model_path, out_dir)
    if not rows:
        raise SystemExit("No season had enough clear pixels.")
    with open(out_dir / "seasons.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out_dir / "seasons.json").write_text(json.dumps(rows, indent=2))
    print(f"wrote {out_dir / 'seasons.csv'}")
