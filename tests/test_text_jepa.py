import numpy as np
import pytest
import torch

import neighbours
import paraphrases
import text_jepa
from configurations import N_CONFIGS, decode
from text_jepa import DIM, Encoder, embed_all, lejepa, sigreg


def test_encoder_shape_and_size() -> None:
    model = Encoder()
    tokens = torch.as_tensor(paraphrases.tokenize(["a small red cone", "low camera"]))
    assert model(tokens).shape == (2, DIM)
    assert sum(p.numel() for p in model.parameters()) < 8e6


def test_sigreg_matches_the_source() -> None:
    # in one dimension the directions are +1 or -1 and the statistic is even: no randomness
    x = np.random.default_rng(0).normal(size=200) * 2
    t = np.linspace(0, 3, 17)
    weights = np.full(17, 2 * 3 / 16)  # EppsPulley of stable-pretraining, written out
    weights[[0, -1]] = 3 / 16
    target = np.exp(-0.5 * t**2)
    error = (np.cos(x[:, None] * t).mean(0) - target) ** 2 + np.sin(x[:, None] * t).mean(0) ** 2
    expected = error @ (weights * target) * 200
    z = torch.as_tensor(x[:, None], dtype=torch.float32)  # (200, 1)
    assert sigreg(z).item() == pytest.approx(expected, rel=1e-4)


def test_sigreg_prefers_gaussian_to_collapse() -> None:
    torch.manual_seed(0)
    assert sigreg(torch.randn(512, DIM)) < sigreg(torch.zeros(512, DIM)) / 100


def test_lejepa_invariance(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(text_jepa, "LAMBDA", 0.0)
    z = torch.randn(1, 8, DIM)
    z = torch.cat([z, z + 2])  # (2, 8, DIM), each view is at 1 from the mean view
    assert lejepa(z).item() == pytest.approx(1.0)


def test_a_few_steps_lower_the_loss() -> None:
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    model = Encoder()
    optimizer = torch.optim.AdamW(model.parameters(), lr=text_jepa.LEARNING_RATE)
    K = neighbours.kernel(np.arange(N_CONFIGS))
    values = []
    for _ in range(5):
        chosen = rng.integers(N_CONFIGS, size=16)
        configs = np.concatenate([chosen, neighbours.draw(K, chosen, rng)])
        captions = [paraphrases.paraphrase(decode(i), rng) for i in configs]
        z = model(torch.as_tensor(paraphrases.tokenize(captions))).view(2, 16, DIM)
        value = lejepa(z)
        optimizer.zero_grad()
        value.backward()
        optimizer.step()
        values.append(value.item())
    assert np.isfinite(values).all() and values[-1] < values[0]


def test_embed_all() -> None:
    torch.manual_seed(0)
    model = Encoder()
    embeddings = embed_all(model)
    assert embeddings.shape == (N_CONFIGS, DIM)
    assert np.array_equal(embeddings, embed_all(model))
    assert len(np.unique(embeddings.round(6), axis=0)) == N_CONFIGS


def test_dim_ends_a_block_of_eigenvalues() -> None:
    # inside a block of equal eigenvalues, two trainings need not agree up to a rotation
    _ = neighbours.spectral(neighbours.kernel(np.arange(N_CONFIGS)), DIM)
