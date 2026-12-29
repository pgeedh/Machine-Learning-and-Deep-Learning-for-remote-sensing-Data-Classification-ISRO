# 1. The data

A satellite image is a stack of grids, one per **band** (a slice of the light
spectrum). LISS-III on ISRO's Resourcesat satellites records four, at 23.5 m
per pixel:

| Band | Light | What it shows |
|---|---|---|
| BAND2 | green | general vegetation and water |
| BAND3 | red | absorbed strongly by healthy leaves |
| BAND4 | near infrared | reflected strongly by healthy leaves |
| BAND5 | shortwave infrared | moisture in soil and plants |

Because leaves absorb red and reflect near infrared, the ratio
`NDVI = (NIR - red) / (NIR + red)` is high over growing crops.

## Getting ISRO imagery

1. Create a free account at [Bhoonidhi](https://bhoonidhi.nrsc.gov.in/), NRSC's data hub.
2. Search for Resourcesat LISS-III over your area. Choose a cloud-free date.
3. Download the product and run:

       python -m isro_farmland prepare-liss3 path/to/product.zip --name my_area

Read the licence shown with your download and credit ISRO/NRSC.

The reader expects one GeoTIFF per band, named like `BAND2.tif`. It is tested on
generated files that follow this layout, **not yet on a real Bhoonidhi
product**.

Do not scrape Bhuvan, ISRO's map viewer. Its terms allow viewing only and forbid
bulk download and derivative works without written permission.

## The stand-in used here

So that everything runs without an account, `prepare-demo` uses Sentinel-2
(European Space Agency) bands that match LISS-III's four, averaged to 23.5 m.
**It is not ISRO data.** The sensors differ in band edges, noise and viewing
time, so scores on real LISS-III will differ.

## Labels

Supervised learning needs an answer for every pixel. These come from
[ESA WorldCover 2021](https://esa-worldcover.org/) (CC BY 4.0), a global 10 m
land-cover map. It is itself a model's output with its own errors, so a score
here means "agreement with WorldCover", not "agreement with the ground".

Its single "cropland" class does not name crops. Crop type needs field surveys.

## Known blemishes in the stand-in

Winter scenes are single dates chosen for low cloud, without per-pixel cloud
removal, so a few carry some haze. Summer and monsoon scenes are composites of
two dates with clouds masked out.
