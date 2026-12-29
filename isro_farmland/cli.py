"""Command line entry point: python -m isro_farmland <command>."""

from __future__ import annotations

import argparse
from pathlib import Path

from .config import SITES


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="isro_farmland", description="Map Indian farmland from satellite images.")
    parser.add_argument("--data", type=Path, default=Path("data"), help="data folder (default: data)")
    commands = parser.add_subparsers(dest="command", required=True)

    demo = commands.add_parser("prepare-demo", help="download open Sentinel-2 stand-in scenes and labels")
    demo.add_argument("--sites", nargs="+", choices=sorted(SITES), default=list(SITES))
    demo.add_argument("--seasons", nargs="*", choices=["zaid", "kharif"], default=[],
                      help="also add summer and/or monsoon views of each site")

    liss = commands.add_parser("prepare-liss3", help="prepare an ISRO LISS-III product from Bhoonidhi")
    liss.add_argument("product", type=Path, help="product folder or .zip")
    liss.add_argument("--name", required=True, help="scene name; start with test_ to hold it out")

    fit = commands.add_parser("train", help="train the U-Net")
    fit.add_argument("--epochs", type=int, default=30)
    fit.add_argument("--batch", type=int, default=32)
    fit.add_argument("--lr", type=float, default=1e-3)
    fit.add_argument("--out", type=Path, default=Path("runs/default"))

    check = commands.add_parser("evaluate", help="score the U-Net against a per-pixel baseline")
    check.add_argument("--model", type=Path, default=Path("runs/default/model.pt"))

    guess = commands.add_parser("predict", help="map one prepared scene")
    guess.add_argument("scene", type=Path, help="a .npz file from data/scenes")
    guess.add_argument("--model", type=Path, default=Path("runs/default/model.pt"))
    guess.add_argument("--out", type=Path, default=Path("outputs"))

    trend = commands.add_parser("seasons", help="crop vigour by season and year (not soil fertility)")
    trend.add_argument("--sites", nargs="+", choices=sorted(SITES), default=["punjab_ludhiana"])
    trend.add_argument("--years", nargs="+", type=int, default=list(range(2019, 2027)))
    trend.add_argument("--model", type=Path, default=Path("runs/default/model.pt"))
    trend.add_argument("--out", type=Path, default=Path("outputs/seasons"))

    args = parser.parse_args(argv)
    scenes_dir = args.data / "scenes"

    # Imports are local so that `--help` stays fast.
    if args.command == "prepare-demo":
        from .download import prepare_season_site, prepare_sentinel_site
        for name in args.sites:
            prepare_sentinel_site(name, args.data)
            for season in args.seasons:
                prepare_season_site(name, season, args.data)
    elif args.command == "prepare-liss3":
        prepare_liss3(args.product, args.name, args.data)
    elif args.command == "seasons":
        from .seasons import run
        run(args.sites, args.years, args.data, args.model, args.out)
    elif args.command == "train":
        from .engine import train
        train(scenes_dir, args.out, epochs=args.epochs, batch=args.batch, lr=args.lr)
    elif args.command == "evaluate":
        from .engine import evaluate
        evaluate(scenes_dir, args.model)
    elif args.command == "predict":
        from .engine import load_model, pick_device, predict_scene
        from .export import export
        from .scene import load_scene
        device = pick_device()
        scene = load_scene(args.scene)
        export(scene, predict_scene(load_model(args.model, device), scene["image"], device), args.out)


def prepare_liss3(product: Path, name: str, data_dir: Path) -> Path:
    from rasterio.warp import transform_bounds
    from rasterio.transform import array_bounds

    from .download import fetch_worldcover
    from .scene import read_liss3, save_scene, warp_labels

    bands, valid, transform, crs = read_liss3(product)
    shape = bands.shape[1:]
    bbox = transform_bounds(crs, "EPSG:4326", *array_bounds(*shape, transform))
    labels = warp_labels(fetch_worldcover(bbox, data_dir / "worldcover"), transform, crs, shape)
    out = data_dir / "scenes" / f"{name}.npz"
    save_scene(out, bands, valid, labels, transform, crs)
    print(f"prepared {out} ({shape[1]} x {shape[0]} px)")
    return out
