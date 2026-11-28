import itertools
from pathlib import Path

import numpy as np
import pytest

import configurations
from dataset import N_POSITIONS, denormalize, held_out, image_index, load, normalize, views

N_CONFIGS = configurations.N_CONFIGS
SHAPE = configurations.SHAPE


def test_load_maps_the_npz(tmp_path: Path) -> None:
    images = np.random.default_rng(0).integers(0, 256, (10, 64, 64, 3), dtype=np.uint8)
    path = str(tmp_path / "fake.npz")
    np.savez(path, images=images)
    loaded = load(path)
    assert isinstance(loaded, np.memmap)
    assert loaded.dtype == np.uint8
    assert np.array_equal(loaded, images)


def test_load_rejects_compressed_npz(tmp_path: Path) -> None:
    path = str(tmp_path / "fake.npz")
    np.savez_compressed(path, images=np.zeros((2, 64, 64, 3), dtype=np.uint8))
    with pytest.raises(ValueError):
        _ = load(path)


def test_image_index_is_row_major() -> None:
    # same order as array.reshape([6, 6, 2, 3, 3, 40, 40, 64, 64, 3]) in the dataset README
    full = (*SHAPE, N_POSITIONS, N_POSITIONS)
    for config in [(0, 0, 0, 0, 0), (2, 0, 1, 0, 2), (5, 5, 1, 2, 2)]:
        for h, v in itertools.product([0, 7, 39], repeat=2):
            row = image_index(configurations.encode(config), h, v)
            assert row == np.ravel_multi_index((*config, h, v), full)
    assert image_index(N_CONFIGS - 1, 39, 39) == 1_036_800 - 1


@pytest.mark.parametrize("args", [(-1, 0, 0), (N_CONFIGS, 0, 0), (0, 40, 0), (0, 0, -1)])
def test_image_index_rejects_bad_input(args: tuple[int, int, int]) -> None:
    with pytest.raises(ValueError):
        _ = image_index(*args)


def test_normalize_roundtrip() -> None:
    images = np.random.default_rng(0).integers(0, 256, (4, 64, 64, 3), dtype=np.uint8)
    images[0, 0, 0] = (0, 255, 128)
    x = normalize(images)
    assert x.shape == (4, 3, 64, 64) and x.dtype == np.float32
    assert x.min() == -1 and x.max() == 1
    assert x[0, 1, 0, 0] == 1  # channel moved from last to second axis
    assert np.array_equal(denormalize(x), images)


def test_views_show_the_configuration_and_its_neighbour() -> None:
    # fake images: 3 configurations, every pixel of a photo holds its row
    n_views = N_POSITIONS**2
    images = np.arange(3 * n_views)[:, None, None, None] * np.ones((1, 2, 2, 3), dtype=int)
    config_index = np.array([2, 0, 1, 2] * 50)
    neighbour_index = np.array([2, 1, 1, 0] * 50)
    a, b = views(images, config_index, neighbour_index, np.random.default_rng(0))
    assert a.shape == b.shape == (200, 2, 2, 3)
    assert np.array_equal(a[:, 0, 0, 0] // n_views, config_index)
    assert np.array_equal(b[:, 0, 0, 0] // n_views, neighbour_index)


def test_views_are_two_different_positions() -> None:
    images = np.arange(N_POSITIONS**2)  # one configuration, the "image" is its row
    zeros = np.zeros(5000, dtype=int)
    a, b = views(images, zeros, zeros, np.random.default_rng(0))
    assert np.all(a != b)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_held_out_keeps_every_value_in_training(seed: int) -> None:
    test = held_out(seed, 65)
    assert len(set(test.tolist())) == 65
    assert np.array_equal(test, held_out(seed, 65))  # same seed, same split
    train = [configurations.decode(i) for i in range(N_CONFIGS) if i not in set(test.tolist())]
    for k, n in enumerate(SHAPE):
        assert {config[k] for config in train} == set(range(n))


def test_held_out_rejects_too_many() -> None:
    with pytest.raises(ValueError):
        _ = held_out(0, N_CONFIGS)
