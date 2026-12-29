"""Facts about the sensor, the labels and the example sites."""

from __future__ import annotations

# Resourcesat LISS-III bands, in the order the model receives them.
# Each entry is (LISS-III band file, meaning, matching Sentinel-2 asset).
BANDS = (
    ("BAND2", "green", "green"),
    ("BAND3", "red", "red"),
    ("BAND4", "near infrared", "nir"),
    ("BAND5", "shortwave infrared", "swir16"),
)

PIXEL_SIZE_M = 23.5  # LISS-III ground sampling distance

# Model classes. Index 0 is farmland so that it reads first in every report.
CLASS_NAMES = ("farmland", "trees", "built-up", "water", "other")
CLASS_COLOURS = ((240, 200, 60), (40, 120, 50), (200, 60, 60), (50, 110, 200), (170, 160, 150))
FARMLAND = 0
IGNORE = 255  # pixels with no image or no label; excluded from loss and scores

# ESA WorldCover code -> model class. Codes not listed (0 = no data) are ignored.
WORLDCOVER_TO_CLASS = {
    40: 0,   # cropland
    10: 1,   # tree cover
    95: 1,   # mangroves
    50: 2,   # built-up
    80: 3,   # permanent water
    20: 4,   # shrubland
    30: 4,   # grassland
    60: 4,   # bare or sparse vegetation
    70: 4,   # snow and ice
    90: 4,   # herbaceous wetland
    100: 4,  # moss and lichen
}

# Example areas as (west, south, east, north) in degrees, spread over different
# Indian farming landscapes. "test" sites are never seen during training.
SITES = {
    "punjab_ludhiana": {"bbox": (75.55, 30.55, 75.85, 30.80), "role": "train"},
    "maharashtra_nashik": {"bbox": (74.05, 19.95, 74.35, 20.20), "role": "train"},
    "andhra_godavari": {"bbox": (81.65, 16.55, 81.95, 16.80), "role": "train"},
    "bengal_bardhaman": {"bbox": (87.75, 23.15, 88.05, 23.40), "role": "train"},
    "tamilnadu_thanjavur": {"bbox": (79.00, 10.65, 79.30, 10.90), "role": "train"},
    "karnataka_davangere": {"bbox": (75.80, 14.35, 76.10, 14.60), "role": "train"},
    "mp_hoshangabad": {"bbox": (77.60, 22.55, 77.90, 22.80), "role": "train"},
    "haryana_karnal": {"bbox": (76.85, 29.55, 77.15, 29.80), "role": "test"},
    "karnataka_mandya": {"bbox": (76.75, 12.40, 77.05, 12.65), "role": "test"},
    "telangana_warangal": {"bbox": (79.45, 17.85, 79.75, 18.10), "role": "test"},
}
