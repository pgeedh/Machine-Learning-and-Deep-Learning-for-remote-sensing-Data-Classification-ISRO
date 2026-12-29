# Farmland mapping for India with deep learning

Label every pixel of a satellite image of India as **farmland, trees, built-up,
water or other**, and learn how that works while doing it.

The model reads the four bands of the LISS-III sensor on ISRO's Resourcesat
satellites. The repository grew out of a course on remote sensing data
classification taught by Dr. Anil Kumar for ISRO.

> **What data is this trained on?** Sentinel-2 imagery reduced to LISS-III's four
> bands and 23.5 m pixels, because ISRO's Bhoonidhi hub needs a personal login.
> It is **not ISRO data**, and accuracy on real LISS-III has not been measured.
> You can [prepare real LISS-III products](docs/01-data.md) with one command.

## Results

| Test | Model | Accuracy | Mean IoU | Farmland IoU |
|---|---|---|---|---|
| held-out blocks | per-pixel baseline | 0.723 | 0.328 | 0.727 |
| held-out blocks | U-Net | 0.869 | 0.638 | 0.867 |
| held-out sites | per-pixel baseline | 0.574 | 0.313 | 0.562 |
| held-out sites | U-Net | 0.736 | 0.554 | 0.668 |
| held-out sites, other seasons | per-pixel baseline | 0.616 | 0.330 | 0.604 |
| held-out sites, other seasons | U-Net | 0.736 | 0.518 | 0.697 |

Farmland IoU of the U-Net on each held-out site:

| Site | Farmland IoU |
|---|---|
| haryana_karnal | 0.901 |
| karnataka_mandya | 0.398 |
| telangana_warangal | 0.506 |

### Does training on all seasons help?

| Held-out sites, winter scenes | Winter-only training | All-season training |
|---|---|---|
| Mean IoU | 0.397 | 0.554 |
| Farmland IoU, haryana_karnal | 0.905 | 0.901 |
| Farmland IoU, karnataka_mandya | 0.204 | 0.398 |
| Farmland IoU, telangana_warangal | 0.740 | 0.506 |

Not every site improves: farmland IoU in Telangana (Warangal) is lower with all-season training. The southern sites remain much weaker than the northern one.

"Held-out" means never used in training. Scores measure agreement with ESA
WorldCover, not with field surveys. The model is usable on the northern plains
and weak on the southern sites; check the preview before relying on a map.

Download the trained model and scenes from Hugging Face:
[model](https://huggingface.co/PruthviGeedh/india-farmland-unet),
[dataset](https://huggingface.co/datasets/PruthviGeedh/india-farmland-4band).

### Example: Karnal, Haryana (never seen in training)

![Input, model output and reference map](docs/example_haryana.png)

Left to right: satellite image (crops appear red), the model's map, and
WorldCover. Yellow is farmland, green trees, red built-up, blue water, grey other.
This is the model's best held-out site, not a typical one for the south.

## Quick start

Needs Python 3.9 or newer and about 1 GB of disk space.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

python -m isro_farmland prepare-demo --seasons zaid kharif   # download scenes and labels
python -m isro_farmland train --epochs 16
python -m isro_farmland evaluate
python -m isro_farmland predict data/scenes/haryana_karnal.npz
```

`predict` writes a georeferenced class map (GeoTIFF), a preview picture and the
farmland area.

## Seasons and years

```bash
python -m isro_farmland seasons --sites punjab_ludhiana --years 2019 2020 2021
```

Reports crop vigour and how often fields are cropped. **It does not predict soil
fertility**; [here is why](docs/04-seasons.md).

## Learn

1. [The data](docs/01-data.md): bands, labels, getting ISRO imagery
2. [How the network learns](docs/02-deep-learning.md)
3. [Knowing whether it works](docs/03-evaluation.md)
4. [Seasons and fertility](docs/04-seasons.md)
5. [Exercises](docs/05-exercises.md)

## Layout

| File | Job |
|---|---|
| `isro_farmland/config.py` | bands, classes, example sites |
| `isro_farmland/scene.py` | read imagery, align labels |
| `isro_farmland/download.py` | fetch open data |
| `isro_farmland/dataset.py` | tiles, leak-free split, augmentation |
| `isro_farmland/model.py` | the U-Net |
| `isro_farmland/baseline.py` | per-pixel model to compare against |
| `isro_farmland/engine.py` | train, predict, evaluate |
| `isro_farmland/seasons.py` | season-by-year analysis |
| `scripts/publish_hf.py` | publish dataset and model to Hugging Face |

Run the tests, which need no downloads, with `pytest`.

## Attribution and licence

Code: [MIT](LICENSE). Contains modified Copernicus Sentinel data. Labels:
© ESA WorldCover project 2021, processed by the ESA WorldCover consortium from
modified Copernicus Sentinel data (CC BY 4.0).

The course certificate is [here](certificate_20221001552545.pdf).

## Author

Pruthvi Omkar Geedh ([pgeedh](https://github.com/pgeedh))
