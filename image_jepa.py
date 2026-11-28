"""Image JEPA: a small CNN trained with LeJEPA on pairs of photos of two neighbours.

The two views of a pair are a photo of a configuration and a photo of one of its neighbours
(neighbours.py, the same pairs of configurations as the text JEPA), at two arm positions,
with no augmentation: colour is an attribute to keep. Loss from Balestriero & LeCun, LeJEPA,
arXiv:2511.08544, Listing 1 (SIGReg) and Listing 2 (LeJEPA).
Train: uv run python image_jepa.py [--data mpi3d_real.npz] [--steps 20000]
"""

import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

import configurations
import dataset
import neighbours

N_CONFIGS = configurations.N_CONFIGS

DIM = 32  # embedding dimension shared with the text JEPA
LAMBDA = 0.05  # weight of SIGReg, starting point recommended in the paper
SLICES = 1024  # random directions of SIGReg, same recommendation
POSITIONS = range(0, dataset.N_POSITIONS, 10)  # arm positions averaged by embed_all, per axis

DATA = "/data/personal/datasets/mpi3d/mpi3d_real.npz"  # on a Spark, see data/MANIFEST.md
STEPS = 20000
BATCH_SIZE = 256  # configurations per step, each seen under two views
LEARNING_RATE = 2e-3  # with BATCH_SIZE and WEIGHT_DECAY, from MINIMAL.md of rbalestr-lab/lejepa
WEIGHT_DECAY = 5e-2
WARMUP = 1000  # steps of linear warmup from 1 % of the learning rate, as in MINIMAL.md
SEED = 0


class Encoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 3, stride=2, padding=1)
        self.norm1 = nn.BatchNorm2d(64)
        self.conv2 = nn.Conv2d(64, 128, 3, stride=2, padding=1)
        self.norm2 = nn.BatchNorm2d(128)
        self.conv3 = nn.Conv2d(128, 256, 3, stride=2, padding=1)
        self.norm3 = nn.BatchNorm2d(256)
        self.conv4 = nn.Conv2d(256, 512, 3, stride=2, padding=1)
        self.norm4 = nn.BatchNorm2d(512)
        self.head = nn.Linear(512 * 4 * 4, DIM)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.norm1(self.conv1(images)))  # (B, 64, 32, 32)
        x = F.relu(self.norm2(self.conv2(x)))  # (B, 128, 16, 16)
        x = F.relu(self.norm3(self.conv3(x)))  # (B, 256, 8, 8)
        x = F.relu(self.norm4(self.conv4(x)))  # (B, 512, 4, 4)
        return self.head(x.flatten(1))  # (B, DIM)


def sigreg(z: torch.Tensor) -> torch.Tensor:
    """Epps-Pulley distance of z (B, DIM) to N(0, I), averaged over random directions."""
    directions = torch.randn(z.shape[1], SLICES, device=z.device)
    directions = directions / directions.norm(dim=0)  # (DIM, SLICES), unit columns
    t = torch.linspace(-5, 5, 17, device=z.device)  # integration points
    target = torch.exp(-0.5 * t**2)  # characteristic function of N(0, 1), also the weight
    x = (z @ directions).unsqueeze(2) * t  # (B, SLICES, 17)
    # |mean(exp(i x)) - target|^2, written with cos and sin as in the official epps_pulley.py
    error = (x.cos().mean(dim=0) - target).square() + x.sin().mean(dim=0).square()
    return (torch.trapz(error * target, t, dim=1) * z.shape[0]).mean()


def lejepa(z: torch.Tensor) -> torch.Tensor:
    """LeJEPA loss of V views of B configurations; z is (V, B, DIM)."""
    prediction = (z.mean(dim=0) - z).square().mean()  # each view predicts the mean view
    regularization = torch.stack([sigreg(view) for view in z]).mean()
    return (1 - LAMBDA) * prediction + LAMBDA * regularization


@torch.no_grad()
def embed_all(model: Encoder, images: np.ndarray) -> np.ndarray:
    """Mean embedding of a few arm positions for each configuration; sets model to eval."""
    model.eval()
    device = next(model.parameters()).device
    embeddings = np.zeros((N_CONFIGS, DIM))
    for i in range(N_CONFIGS):
        rows = [dataset.image_index(i, h, v) for h in POSITIONS for v in POSITIONS]
        x = torch.as_tensor(dataset.normalize(images[rows]))  # (len(POSITIONS)**2, 3, 64, 64)
        embeddings[i, :] = model(x.to(device)).mean(dim=0).cpu().numpy()
    return embeddings  # (N_CONFIGS, DIM)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=DATA)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    print(f"seed {args.seed}, held-out seed {dataset.HELD_OUT_SEED}")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    images = dataset.load(args.data)  # (1036800, 64, 64, 3) uint8
    test_pool = dataset.held_out(dataset.HELD_OUT_SEED, dataset.N_HELD_OUT)
    train_pool = np.setdiff1d(np.arange(N_CONFIGS), test_pool)
    K = neighbours.kernel(train_pool)  # (len(train_pool), len(train_pool))

    model = Encoder().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.01, total_iters=WARMUP)
    for step in range(args.steps):
        chosen = rng.integers(len(train_pool), size=args.batch_size)
        moved = neighbours.draw(K, chosen, rng)  # view 2 shows a neighbour of view 1
        # each is (B, 64, 64, 3)
        first, second = dataset.views(images, train_pool[chosen], train_pool[moved], rng)
        x = torch.as_tensor(dataset.normalize(np.concatenate([first, second])))  # (2B, 3, 64, 64)
        z = model(x.to(device)).view(2, args.batch_size, DIM)  # (V, B, DIM)
        value = lejepa(z)
        optimizer.zero_grad()
        value.backward()
        optimizer.step()
        scheduler.step()
        if step % 100 == 0:
            print(f"step {step}: loss {value.item():.4f}")

    os.makedirs("checkpoints", exist_ok=True)
    torch.save(model.state_dict(), "checkpoints/image_jepa.pt")
