import numpy as np
import pytest

import dataset
import neighbours
from configurations import N_CONFIGS, encode
from neighbours import draw, kernel, spectral

ALL = np.arange(N_CONFIGS)
TRAIN = np.setdiff1d(ALL, dataset.held_out(dataset.HELD_OUT_SEED, dataset.N_HELD_OUT))
COLOR, SHAPE, SIZE, CAMERA, BACKGROUND = neighbours.EPS.values()
# probability that no factor moves, away from the ends of the camera path
KEEP = (1 - 2 * COLOR) * (1 - SHAPE) * (1 - SIZE) * (1 - 2 * CAMERA) * (1 - BACKGROUND)


def test_kernel_is_the_product_of_the_factor_graphs() -> None:
    K = kernel(ALL)
    assert K.shape == (N_CONFIGS, N_CONFIGS)
    assert np.allclose(K, K.T) and np.allclose(K.sum(axis=1), 1)
    a = encode((0, 0, 0, 1, 0))
    assert K[a, a] == pytest.approx(KEEP)
    # colour is a cycle: white reaches olive and green, never red
    color = COLOR / (1 - 2 * COLOR)  # one edge of the cycle, relative to keeping the colour
    assert K[a, encode((5, 0, 0, 1, 0))] == pytest.approx(KEEP * color)
    assert K[a, encode((1, 0, 0, 1, 0))] == pytest.approx(KEEP * color)
    assert K[a, encode((2, 0, 0, 1, 0))] == 0
    # shape is a complete graph: its eps is shared between the five other shapes
    shape = SHAPE / 5 / (1 - SHAPE)
    assert K[a, encode((0, 3, 0, 1, 0))] == pytest.approx(KEEP * shape)
    # camera height is a path: top and bottom are not neighbours, and an end has one edge
    top = encode((0, 0, 0, 0, 0))
    assert K[a, encode((0, 0, 0, 2, 0))] == pytest.approx(KEEP * CAMERA / (1 - 2 * CAMERA))
    assert K[top, encode((0, 0, 0, 2, 0))] == 0
    assert K[top, top] == pytest.approx(KEEP * (1 - CAMERA) / (1 - 2 * CAMERA))
    # two factors move together with the product of their probabilities
    assert K[a, encode((1, 3, 0, 1, 0))] == pytest.approx(KEEP * color * shape)


def test_kernel_of_a_pool_cancels_the_moves_out_of_it() -> None:
    K, full = kernel(TRAIN), kernel(ALL)
    assert K.shape == (len(TRAIN), len(TRAIN))
    assert np.allclose(K, K.T) and np.allclose(K.sum(axis=1), 1)
    inside = full[np.ix_(TRAIN, TRAIN)]
    off_diagonal = ~np.eye(len(TRAIN), dtype=bool)
    assert np.array_equal(K[off_diagonal], inside[off_diagonal])
    assert np.allclose(np.diag(K), np.diag(inside) + 1 - inside.sum(axis=1))


def test_kernel_rejects_an_unknown_graph(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(neighbours.GRAPHS, "object_size", "star")
    with pytest.raises(ValueError):
        _ = kernel(ALL)


def test_kernel_rejects_an_eps_too_large(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(neighbours.EPS, "object_color", 0.6)
    with pytest.raises(ValueError):
        _ = kernel(ALL)


def test_draw_follows_the_kernel() -> None:
    K = kernel(TRAIN)
    a = int(np.argmin(np.diag(K)))  # the row that moves the most
    drawn = draw(K, np.full(200_000, a), np.random.default_rng(0))
    frequencies = np.bincount(drawn, minlength=len(K)) / len(drawn)
    assert np.all(frequencies[K[a] == 0] == 0)
    assert np.abs(frequencies - K[a]).max() < 0.005


def test_draw_takes_one_neighbour_per_row() -> None:
    K = kernel(TRAIN)
    rows = np.random.default_rng(0).integers(len(K), size=512)
    drawn = draw(K, rows, np.random.default_rng(1))
    assert drawn.shape == (512,)
    assert np.all(K[rows, drawn] > 0)
    assert abs(np.mean(drawn == rows) - np.diag(K).mean()) < 0.1  # 0.52 with the default EPS


def test_spectral_is_whitened_and_optimal() -> None:
    K = kernel(TRAIN)
    h = spectral(K, 32)
    assert h.shape == (len(TRAIN), 32)
    assert np.allclose(h.mean(axis=0), 0)
    assert np.allclose(h.T @ h / len(h), np.eye(32))
    # proposition 1: the mean squared distance of a pair is 2 * sum(1 - eigenvalue)
    values = np.sort(np.linalg.eigvalsh(K))[::-1]
    distance = np.sum(K / len(K) * ((h[:, None] - h[None]) ** 2).sum(axis=2))
    assert distance == pytest.approx(2 * np.sum(1 - values[1:33]))


def test_spectral_rejects_a_dimension_inside_a_block() -> None:
    K = kernel(ALL)
    _ = spectral(K, 32)  # 2 + 2 + 2 + 4 + 5 + 3 + 10 + 4 eigenvalues, the end of a block
    with pytest.raises(ValueError):
        _ = spectral(K, 31)
    # pairs of one same configuration: the kernel is the identity and no dimension has a gap
    with pytest.raises(ValueError):
        _ = spectral(np.eye(N_CONFIGS), 32)
