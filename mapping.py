"""Map from the text space to the image space, fitted on the pairs found by alignment.match.

The two JEPAs agree up to a rotation only roughly: an affine map leaves 26 % of the variance
of the image embeddings unexplained on held-out configurations, this small MLP 2 %.
"""

import numpy as np
import torch
from torch import nn

WIDTH = 256
STEPS = 2000
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-2


class Map(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.register_buffer("scale", torch.ones(4, dim))  # mean and std of both spaces
        self.fc1 = nn.Linear(dim, WIDTH)
        self.fc2 = nn.Linear(WIDTH, WIDTH)
        self.fc3 = nn.Linear(WIDTH, dim)

    def forward(self, text: torch.Tensor) -> torch.Tensor:
        text_mean, text_std, image_mean, image_std = self.scale
        x = (text - text_mean) / text_std  # (B, DIM)
        x = nn.functional.gelu(self.fc1(x))  # (B, WIDTH)
        x = nn.functional.gelu(self.fc2(x))
        return self.fc3(x) * image_std + image_mean  # (B, DIM), image space


def fit(text: np.ndarray, image: np.ndarray, seed: int) -> Map:
    """Map trained so that row i of text lands on row i of image; both are (N, DIM)."""
    torch.manual_seed(seed)
    x = torch.tensor(text, dtype=torch.float32)
    y = torch.tensor(image, dtype=torch.float32)
    model = Map(x.shape[1])
    model.scale.copy_(torch.stack([x.mean(dim=0), x.std(dim=0), y.mean(dim=0), y.std(dim=0)]))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    for _ in range(STEPS):
        value = ((model(x) - y) / model.scale[3]).square().mean()
        optimizer.zero_grad()
        value.backward()
        optimizer.step()
    return model.eval()
