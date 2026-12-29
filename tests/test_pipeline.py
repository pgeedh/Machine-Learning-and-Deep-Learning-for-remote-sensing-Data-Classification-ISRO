"""Offline tests on small made-up data. No downloads."""

import numpy as np
import pytest
import rasterio
import torch
from rasterio.transform import from_origin

from isro_farmland.config import FARMLAND, IGNORE
from isro_farmland.dataset import BLOCK, TileDataset, tile_positions
from isro_farmland.download import has_offset, to_reflectance, worldcover_tiles
from isro_farmland.engine import predict_scene, scene_role
from isro_farmland.metrics import confusion, scores
from isro_farmland.model import UNet
from isro_farmland.scene import load_scene, map_worldcover, read_liss3, save_scene, standardise


def test_standardise_ignores_invalid_pixels():
    bands = np.random.default_rng(0).integers(1, 500, (4, 32, 32))
    valid = np.ones((32, 32), dtype=bool)
    valid[:5] = False
    out = standardise(bands, valid)
    assert np.all(out[:, :5] == 0)
    assert np.allclose(out[:, valid].mean(axis=1), 0, atol=1e-5)
    assert np.allclose(out[:, valid].std(axis=1), 1, atol=1e-4)


def test_worldcover_codes_map_to_classes():
    mapped = map_worldcover(np.array([40, 10, 50, 80, 30, 0]))
    assert mapped.tolist() == [FARMLAND, 1, 2, 3, 4, IGNORE]


def test_train_and_validation_pixels_never_overlap():
    size = BLOCK * 5
    cover = {}
    for split in ("train", "val"):
        cover[split] = np.zeros((size, size), dtype=bool)
        for y, x in tile_positions(size, size, 64, split):
            cover[split][y:y + 64, x:x + 64] = True
    assert cover["val"].any() and cover["train"].any()
    assert not (cover["train"] & cover["val"]).any()


def test_augmentation_moves_labels_with_pixels():
    label = np.random.default_rng(1).integers(0, 2, (BLOCK, BLOCK * 3)).astype(np.uint8)
    image = np.repeat(label[None].astype(np.float32) * 10, 4, axis=0)
    scene = {"image": image, "label": label}
    data = TileDataset([scene], "train", 64)
    for i in range(8):
        x, y = data[i]
        assert torch.equal((x[0] > 5).long(), y)


def test_unet_keeps_height_and_width():
    assert UNet()(torch.zeros(2, 4, 64, 96)).shape == (2, 5, 64, 96)


@pytest.mark.parametrize("shape", [(100, 90), (300, 410)])
def test_predict_scene_returns_probabilities_for_any_size(shape):
    probs = predict_scene(UNet(width=4), np.zeros((4, *shape), np.float32), torch.device("cpu"), 128, 32)
    assert probs.shape == (5, *shape)
    assert np.allclose(probs.sum(axis=0), 1, atol=1e-5)


def test_scores_on_a_known_case():
    truth = np.array([0, 0, 0, 1, IGNORE])
    predicted = np.array([0, 0, 1, 1, 0])
    result = scores(confusion(truth, predicted))
    assert result["accuracy"] == pytest.approx(0.75)
    assert result["classes"]["farmland"]["iou"] == pytest.approx(2 / 3)
    assert result["classes"]["water"]["iou"] is None


def test_other_seasons_keep_the_role_of_their_site():
    assert scene_role("karnataka_mandya__zaid") == "test"
    assert scene_role("punjab_ludhiana__kharif") == "train"


def test_reflectance_offset():
    def item(baseline, applied):
        return {"properties": {"s2:processing_baseline": baseline, "earthsearch:boa_offset_applied": applied}}

    with_offset, without = np.array([1200, 3000]), np.array([200, 2000])
    assert has_offset(with_offset, item("04.00", False))
    assert not has_offset(with_offset, item("05.00", True))
    assert not has_offset(with_offset, item("02.11", False))
    assert not has_offset(without, item("05.11", False))  # flag wrong, pixels win
    assert to_reflectance(with_offset, True)[1] == pytest.approx(0.2)
    assert to_reflectance(np.array([0, 3000]), False).tolist() == pytest.approx([0, 0.3])


def test_worldcover_tile_names():
    assert worldcover_tiles((75.5, 30.5, 75.8, 30.8)) == ["N30E075"]


def test_reads_a_liss3_folder_and_round_trips(tmp_path):
    product = tmp_path / "R2_L3_SCENE"
    product.mkdir()
    for number in (2, 3, 4, 5):
        with rasterio.open(product / f"BAND{number}.tif", "w", driver="GTiff", height=8, width=8, count=1,
                           dtype="uint16", crs="EPSG:32643", transform=from_origin(5e5, 3.4e6, 23.5, 23.5)) as dst:
            data = np.arange(64, dtype=np.uint16).reshape(8, 8) + number
            data[0, 0] = 0
            dst.write(data, 1)

    bands, valid, transform, crs = read_liss3(product)
    assert bands.shape == (4, 8, 8) and not valid[0, 0]

    out = tmp_path / "scene.npz"
    save_scene(out, bands, valid, np.zeros((8, 8), np.uint8), transform, crs)
    scene = load_scene(out)
    assert scene["label"][0, 0] == IGNORE and scene["transform"].a == 23.5


def test_missing_band_is_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="BAND2"):
        read_liss3(tmp_path)
