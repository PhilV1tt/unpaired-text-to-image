import numpy as np
import torch

import mapping


def test_fit_learns_a_bent_map() -> None:
    rng = np.random.default_rng(0)
    text = rng.standard_normal((200, 4))
    image = np.tanh(text @ rng.standard_normal((4, 4))) * 3 + 1  # not affine
    model = mapping.fit(text, image, seed=0)
    found = model(torch.tensor(text, dtype=torch.float32)).detach().numpy()
    assert found.shape == (200, 4)
    assert np.mean((found - image) ** 2) < 0.01 * image.var()
