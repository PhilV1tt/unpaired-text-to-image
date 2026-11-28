import numpy as np
import pytest
import torch

import dataset
import image_jepa
from image_jepa import DIM, N_CONFIGS, Encoder, embed_all, lejepa, sigreg

B = 8


def test_encoder_shape_and_size() -> None:
    model = Encoder()
    assert model(torch.randn(B, 3, 64, 64)).shape == (B, DIM)
    n_parameters = sum(p.numel() for p in model.parameters())
    assert 1e6 <= n_parameters <= 8e6  # bounds of the project note


def test_sigreg_gaussian_and_collapsed() -> None:
    torch.manual_seed(0)
    gaussian = sigreg(torch.randn(256, DIM)).item()
    collapsed = sigreg(torch.randn(1, DIM).expand(256, DIM)).item()
    # expectation under N(0, I): sqrt(2 pi) - sqrt(2 pi / 3) = 1.06, the bias term of the
    # theorem "Vanishing gradient bias" of the paper with the weight exp(-t^2 / 2)
    assert gaussian < 2
    assert collapsed > 10 * gaussian


def test_loss_decreases() -> None:
    torch.manual_seed(0)
    model = Encoder()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    images = torch.rand(2 * B, 3, 64, 64) * 2 - 1  # 2 views of B configurations
    values = []
    for _ in range(10):
        value = lejepa(model(images).view(2, B, DIM))
        optimizer.zero_grad()
        value.backward()
        optimizer.step()
        values.append(value.item())
    assert np.all(np.isfinite(values))
    assert values[-1] < values[0]


def test_embed_all_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(image_jepa, "POSITIONS", [0])  # one photo per configuration, for speed
    photo = np.zeros((1, 64, 64, 3), dtype=np.uint8)
    images = np.broadcast_to(photo, (N_CONFIGS * dataset.N_VIEWS, 64, 64, 3))  # no memory used
    embeddings = embed_all(Encoder(), images)
    assert embeddings.shape == (N_CONFIGS, DIM)
    assert np.all(np.isfinite(embeddings))
