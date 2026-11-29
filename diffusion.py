"""Conditional diffusion model: DDPM with classifier-free guidance, for 64x64 images.

The condition is a vector (B, DIM): the embedding of the image by the frozen image JEPA
during training, a text embedding mapped into the image space at generation.
Sources: Ho, Jain & Abbeel 2020 (arXiv:2006.11239), Ho & Salimans 2022 (arXiv:2207.12598).
Train: uv run python diffusion.py [--data mpi3d_real.npz] [--steps 100000] [--channels 32]
"""

import argparse
import copy
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

import configurations
import dataset
import image_jepa

DIM = image_jepa.DIM

DATA = "/data/personal/datasets/mpi3d/mpi3d_real.npz"  # on a Spark, see data/MANIFEST.md
STEPS = 100_000  # hypothesis, not tuned
BATCH_SIZE = 128  # DDPM appendix B
LEARNING_RATE = 2e-4  # DDPM appendix B
SEED = 0
EMA = 0.9999  # decay of the averaged weights that are saved and sampled (DDPM appendix B)
DROP = 0.1  # probability of training without the condition (Ho & Salimans, section 4.2)
CHANNELS = 32

# Noise schedule of DDPM section 4. Index t = 0 .. T - 1 is step t + 1 of the paper.
T = 1000
BETAS = torch.linspace(1e-4, 0.02, T)  # (T,)
ALPHAS = 1 - BETAS
ALPHA_BARS = torch.cumprod(ALPHAS, dim=0)  # (T,)


class Block(nn.Module):
    """Residual block; the embedding of (t, condition) is added between its two convolutions."""

    def __init__(self, c_in: int, c_out: int, emb: int) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(8, c_in)
        self.conv1 = nn.Conv2d(c_in, c_out, 3, padding=1)
        self.emb = nn.Linear(emb, c_out)
        self.norm2 = nn.GroupNorm(8, c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1)
        self.skip = nn.Conv2d(c_in, c_out, 1)

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))  # (B, c_out, H, W)
        h = h + self.emb(emb)[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


# U-Net of DDPM appendix B, cut down: one block per resolution instead of two, no self-attention.
class UNet(nn.Module):
    """Predicts the noise in x_t from t and the condition."""

    def __init__(self, channels: int = CHANNELS) -> None:
        super().__init__()
        emb = 4 * channels
        # frequencies of the Transformer position embedding (Vaswani et al. 2017, section 3.5)
        freqs = 10000 ** (-torch.arange(0, channels, 2) / channels)  # (channels / 2,)
        self.register_buffer("freqs", freqs, persistent=False)
        self.time = nn.Sequential(nn.Linear(channels, emb), nn.SiLU(), nn.Linear(emb, emb))
        self.cond = nn.Sequential(nn.Linear(DIM, emb), nn.SiLU(), nn.Linear(emb, emb))
        self.null = nn.Parameter(torch.zeros(DIM))  # learned stand-in for "no condition"
        self.stem = nn.Conv2d(3, channels, 3, padding=1)
        self.down = nn.ModuleList()
        self.up = nn.ModuleList()
        c = channels
        for w in [channels, 2 * channels, 4 * channels, 8 * channels]:  # at 64, 32, 16, 8 pixels
            self.down.append(Block(c, w, emb))
            self.up.insert(0, Block(2 * w, c, emb))  # its input is the upsampled map and the skip
            c = w
        self.middle = Block(c, c, emb)
        self.out = nn.Sequential(
            nn.GroupNorm(8, channels), nn.SiLU(), nn.Conv2d(channels, 3, 3, padding=1)
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        # x is (B, 3, 64, 64), t is (B,) int in [0, T - 1], condition is (B, DIM)
        angles = t[:, None] * self.freqs  # (B, C / 2)
        emb = self.time(torch.cat([angles.sin(), angles.cos()], dim=1))  # (B, 4C)
        emb = emb + self.cond(condition)
        h = self.stem(x)  # (B, C, 64, 64)
        skips = []
        for block in self.down:
            h = block(h, emb)
            skips.append(h)  # (B, C, 64, 64), (B, 2C, 32, 32), (B, 4C, 16, 16), (B, 8C, 8, 8)
            h = F.avg_pool2d(h, 2)
        h = self.middle(h, emb)  # (B, 8C, 4, 4)
        for block in self.up:
            h = F.interpolate(h, scale_factor=2)  # nearest neighbour
            h = block(torch.cat([h, skips.pop()], dim=1), emb)
        return self.out(h)  # (B, 3, 64, 64)


def diffuse(images: torch.Tensor, t: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
    """x_t from x_0 in one step: q(x_t | x_0) = N(sqrt(abar_t) x_0, (1 - abar_t) I), DDPM eq. 4."""
    abar = ALPHA_BARS.to(images.device)[t][:, None, None, None]  # (B, 1, 1, 1)
    return abar.sqrt() * images + (1 - abar).sqrt() * eps


def loss(
    model: UNet, images: torch.Tensor, condition: torch.Tensor, drop: float = DROP
) -> torch.Tensor:
    """DDPM Algorithm 1, with the condition dropped as in Ho & Salimans Algorithm 1."""
    b = images.shape[0]  # images is (B, 3, 64, 64) in [-1, 1], condition is (B, DIM)
    t = torch.randint(T, (b,), device=images.device)
    eps = torch.randn_like(images)
    dropped = torch.rand(b, device=images.device) < drop  # (B,)
    condition = torch.where(dropped[:, None], model.null, condition)
    return F.mse_loss(model(diffuse(images, t, eps), t, condition), eps)


@torch.no_grad()
def sample(model: UNet, condition: torch.Tensor, guidance: float) -> torch.Tensor:
    """DDPM Algorithm 2 with sigma_t^2 = beta_t; guidance = 0 is plain conditional sampling."""
    b = condition.shape[0]  # condition is (B, DIM)
    x = torch.randn(b, 3, 64, 64, device=condition.device)
    null = model.null.expand(b, -1)
    for i in reversed(range(T)):
        t = torch.full((b,), i, device=x.device)
        eps_cond = model(x, t, condition)
        eps_null = model(x, t, null)
        eps = (1 + guidance) * eps_cond - guidance * eps_null  # Ho & Salimans eq. 6
        z = torch.randn_like(x) if i > 0 else torch.zeros_like(x)
        mean = (x - BETAS[i] / (1 - ALPHA_BARS[i]).sqrt() * eps) / ALPHAS[i].sqrt()
        x = mean + BETAS[i].sqrt() * z
    return x.clamp(-1, 1)  # (B, 3, 64, 64)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=DATA)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--drop", type=float, default=DROP)
    parser.add_argument("--channels", type=int, default=CHANNELS)
    parser.add_argument("--out", default="checkpoints/diffusion.pt")
    args = parser.parse_args()

    print(f"seed {args.seed}, held-out seed {dataset.HELD_OUT_SEED}")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    images = dataset.load(args.data)  # (1036800, 64, 64, 3) uint8
    test_pool = dataset.held_out(dataset.HELD_OUT_SEED, dataset.N_HELD_OUT)
    train_pool = np.setdiff1d(np.arange(configurations.N_CONFIGS), test_pool)
    encoder = image_jepa.Encoder().to(device)
    encoder.load_state_dict(torch.load("checkpoints/image_jepa.pt", map_location=device))
    encoder.eval()

    model = UNet(args.channels).to(device)
    average = copy.deepcopy(model)  # exponential moving average of the weights
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    os.makedirs("checkpoints", exist_ok=True)
    for step in range(args.steps):
        index = []
        for c in rng.choice(train_pool, args.batch_size):
            horizontal, vertical = rng.integers(dataset.N_POSITIONS, size=2)
            index.append(dataset.image_index(int(c), int(horizontal), int(vertical)))
        x = torch.as_tensor(dataset.normalize(images[index])).to(device)  # (B, 3, 64, 64)
        with torch.no_grad():
            condition = encoder(x)  # (B, DIM)
        value = loss(model, x, condition, args.drop)
        optimizer.zero_grad()
        value.backward()
        optimizer.step()
        with torch.no_grad():
            for a, w in zip(average.parameters(), model.parameters(), strict=True):
                a.lerp_(w, 1 - EMA)
        if step % 100 == 0:
            print(f"step {step}: loss {value.item():.4f}", flush=True)
        if step % 1000 == 0 or step == args.steps - 1:
            torch.save(average.state_dict(), args.out)
