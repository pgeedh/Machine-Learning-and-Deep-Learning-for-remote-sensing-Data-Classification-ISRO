# 4. Seasons, years and what "fertility" would take

India's crop calendar has **kharif** (monsoon sowing), **rabi** (winter) and
**zaid** (summer). A field that is bare in May may be full in February.

    python -m isro_farmland seasons --sites punjab_ludhiana --years 2019 2020 2021

For each season it reports, over the farmland mapped by the model:

| Column | Meaning |
|---|---|
| `median_ndvi` | typical greenness |
| `cropped_fraction` | share of farmland with NDVI above 0.4 |
| `model_still_says_farmland` | how well the network recognises those fields that season |
| `clear_farmland_fraction` | how much could be seen through cloud |

It also draws a **cropping intensity** map: how often each field was green.

## Example: Ludhiana, Punjab, 2019 to 2026

| Year | Cropped: rabi | zaid | kharif | Model recognises the fields: rabi | zaid | kharif |
|---|---|---|---|---|---|---|
| 2019 | 99% | 12% | 98% | 97% | 99% | 98% |
| 2020 | 100% | 16% | 97% | 98% | 99% | 98% |
| 2021 | 99% | 14% | 95% | 99% | 99% | 98% |
| 2022 | 97% | 15% | 99% | 98% | 95% | 97% |
| 2023 | 98% | 19% | 98% | 97% | 99% | 96% |
| 2024 | 95% | 18% | 92% | 96% | 93% | 94% |
| 2025 | 95% | 22% | 84% | 99% | 95% | 95% |
| 2026 | 98% | 26% | 88% | 97% | 86% | 97% |

- Nearly all farmland carries a crop in winter and monsoon, and little in summer.
- The network still recognises most fields in summer, when they are largely bare.
- The summer cropped share is higher in later years than in 2019. Two images per season
  are too few to call that a trend; check it against agricultural statistics first.

This is one well-irrigated district, and the model saw it in training for 2021, so
expect weaker recognition elsewhere.

## This is not soil fertility

NDVI shows how much is growing. That depends on soil, and equally on water,
fertiliser, crop choice, sowing date and weather. Persistent high vigour is a
hint about productive land, no more.

Predicting fertility would need measured soil values (organic carbon, nitrogen,
phosphorus, potassium, pH) at known locations, for example from India's Soil
Health Card scheme, with the images as inputs and those measurements as labels.

## Cautions when comparing years

- Each value uses the greenest clear view from two days. A different acquisition
  date can move NDVI without any change on the ground.
- Monsoon cloud removes much of kharif; the season used here is late, 15
  September to 31 October.
