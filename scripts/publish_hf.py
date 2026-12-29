"""Build the Hugging Face dataset and model folders, and optionally upload them.

    python scripts/publish_hf.py              # build into hf_release/ only
    python scripts/publish_hf.py --upload     # also upload (run `hf auth login` first)

Only the open stand-in scenes listed in config.SITES are included. Scenes you
prepared yourself from ISRO products are never uploaded: check the licence of
your download before sharing them.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from isro_farmland.config import CLASS_NAMES, IGNORE, SITES  # noqa: E402

DATASET = "india-farmland-4band"
MODEL = "india-farmland-unet"
GITHUB = "https://github.com/pgeedh/Machine-Learning-and-Deep-Learning-for-remote-sensing-Data-Classification-ISRO"


def results_table(metrics: dict) -> str:
    rows = ["| Test | Model | Accuracy | Mean IoU | Farmland IoU |", "|---|---|---|---|---|"]
    for group, result in metrics.items():
        for key, label in (("baseline", "per-pixel baseline"), ("unet", "U-Net")):
            r = result[key]
            rows.append(f"| {group} | {label} | {r['accuracy']:.3f} | {r['mean_iou']:.3f} "
                        f"| {r['classes']['farmland']['iou']:.3f} |")
    sites = ["", "Farmland IoU of the U-Net on each held-out site:", "", "| Site | Farmland IoU |", "|---|---|"]
    for name, r in metrics["held-out sites"]["unet_by_scene"].items():
        sites.append(f"| {name} | {r['classes']['farmland']['iou']:.3f} |")
    return "\n".join(rows + sites)


def comparison_table(run: Path) -> str:
    """All-season model beside the winter-only one, scored on the same pixels."""
    other = run.parent / "winter_only/metrics.json"
    if not other.exists():
        return ""
    new, old = json.loads((run / "metrics.json").read_text()), json.loads(other.read_text())
    group = "held-out sites"
    rows = ["### Does training on all seasons help?", "",
            "| Held-out sites, winter scenes | Winter-only training | All-season training |", "|---|---|---|",
            f"| Mean IoU | {old[group]['unet']['mean_iou']:.3f} | {new[group]['unet']['mean_iou']:.3f} |"]
    for name in new[group]["unet_by_scene"]:
        a, b = (m[group]["unet_by_scene"][name]["classes"]["farmland"]["iou"] for m in (old, new))
        rows.append(f"| Farmland IoU, {name} | {a:.3f} | {b:.3f} |")
    rows += ["", "Not every site improves: farmland IoU in Telangana (Warangal) is lower with "
             "all-season training. The southern sites remain much weaker than the northern one."]
    return "\n".join(rows)


def dataset_card(files: list[Path]) -> str:
    table = "\n".join(
        f"| {f.stem} | {SITES[f.stem.split('__')[0]]['role']} | {SITES[f.stem.split('__')[0]]['bbox']} |"
        for f in files
    )
    return f"""---
license: cc-by-4.0
task_categories:
- image-segmentation
pretty_name: India Farmland 4-band
tags:
- remote-sensing
- agriculture
- india
- sentinel-2
---

# India Farmland 4-band

Land-cover segmentation scenes over Indian farming regions, using the four bands
that ISRO's LISS-III sensor records (green, red, near infrared, shortwave
infrared) at its 23.5 m pixel size.

**This is not ISRO data.** The images are Sentinel-2, matched to LISS-III's bands
and resolution. Code to prepare real LISS-III products is in the
[GitHub repository]({GITHUB}).

## Files

Each `.npz` holds `image` (float32, 4 x H x W, standardised per scene), `label`
(uint8, H x W), `transform` (affine coefficients) and `crs`.

Label values: {", ".join(f"{i} {n}" for i, n in enumerate(CLASS_NAMES))}, {IGNORE} ignore.

`<site>.npz` is a winter 2021 view. `<site>__zaid` and `<site>__kharif` are summer
and monsoon views of the same place with the **same annual labels**, so a field
can be labelled farmland while bare.

| Scene | Split | Box (W, S, E, N) |
|---|---|---|
{table}

## Limits

Labels come from a global model (ESA WorldCover), not field surveys. "Farmland"
is WorldCover's cropland class and does not name crops.

## Sources and attribution

- Contains modified Copernicus Sentinel data 2021, via the Earth Search catalogue.
- Labels: (c) ESA WorldCover project 2021, contains modified Copernicus Sentinel
  data (2021) processed by the ESA WorldCover consortium. CC BY 4.0. Reprojected
  and merged into five classes.
"""


def model_card(metrics: dict, owner: str, comparison: str) -> str:
    return f"""---
license: mit
pipeline_tag: image-segmentation
datasets:
- {owner}/{DATASET}
tags:
- remote-sensing
- agriculture
- india
- unet
---

# India Farmland U-Net

A small U-Net that labels each 23.5 m pixel as {", ".join(CLASS_NAMES)}. Input:
green, red, near infrared and shortwave infrared, standardised per scene.

Trained on Sentinel-2 stand-in imagery, **not on ISRO LISS-III**; performance on
LISS-III has not been measured.

## Results

{results_table(metrics)}

{comparison}

Scores are agreement with ESA WorldCover 2021, not with field surveys.

## Use

```bash
git clone {GITHUB}
cd Machine-Learning-and-Deep-Learning-for-remote-sensing-Data-Classification-ISRO
pip install -e .
hf download {owner}/{MODEL} model.pt --local-dir runs/default
python -m isro_farmland prepare-demo --sites punjab_ludhiana
python -m isro_farmland predict data/scenes/punjab_ludhiana.npz
```

## Not suitable for

Soil fertility, crop type, yield, or legal or insurance decisions about land.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--upload", action="store_true")
    parser.add_argument("--owner", help="Hugging Face user or organisation (default: you)")
    parser.add_argument("--run", type=Path, default=ROOT / "runs/default")
    args = parser.parse_args()

    owner = args.owner
    api = None
    if args.upload:
        from huggingface_hub import HfApi
        api = HfApi()
        owner = owner or api.whoami()["name"]
    owner = owner or "pgeedh"

    release = ROOT / "hf_release"
    shutil.rmtree(release, ignore_errors=True)
    (release / "dataset").mkdir(parents=True)
    (release / "model").mkdir()

    # An explicit list of known open sites, so private scenes can never slip in.
    files = sorted(p for p in (ROOT / "data/scenes").glob("*.npz") if p.stem.split("__")[0] in SITES)
    if not files:
        raise SystemExit("No prepared demo scenes found in data/scenes.")
    for path in files:
        shutil.copy(path, release / "dataset" / path.name)
    (release / "dataset/README.md").write_text(dataset_card(files))

    metrics = json.loads((args.run / "metrics.json").read_text())
    for name in ("model.pt", "history.json", "metrics.json"):
        shutil.copy(args.run / name, release / "model" / name)
    (release / "model/README.md").write_text(model_card(metrics, owner, comparison_table(args.run)))
    (release / "results.md").write_text(results_table(metrics) + "\n\n" + comparison_table(args.run) + "\n")
    print(f"built {release}: {len(files)} scenes and the model in {args.run.name}")

    if api is None:
        return
    for kind, repo, folder in (("dataset", DATASET, "dataset"), ("model", MODEL, "model")):
        repo_id = f"{owner}/{repo}"
        api.create_repo(repo_id, repo_type=kind, exist_ok=True)
        api.upload_folder(repo_id=repo_id, repo_type=kind, folder_path=release / folder)
        prefix = "datasets/" if kind == "dataset" else ""
        print(f"uploaded https://huggingface.co/{prefix}{repo_id}")


if __name__ == "__main__":
    main()
