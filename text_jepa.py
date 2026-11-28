"""Text JEPA: a small transformer trained with LeJEPA on pairs of wordings of two neighbours.

The two views of a pair are a paraphrase of a configuration and a paraphrase of one of its
neighbours (paraphrases.py, neighbours.py), the good views of Balestriero & LeCun,
arXiv:2610.39302, with the same pairs of configurations as the image JEPA. Loss and optimizer
follow its public recipe, github.com/galilai-group/prh-proof (MIT): LeJEPA._compute_loss and
EppsPulley in stable_pretraining/methods/lejepa.py at revision ab836bf, and the optim block
of train.py.
Train: uv run python text_jepa.py [--steps 20000] [--seed 0] [--out checkpoints/text_jepa.pt]
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

import configurations
import dataset
import neighbours
import paraphrases

N_CONFIGS = configurations.N_CONFIGS

DIM = 32  # embedding dimension shared with the image JEPA
WIDTH = 64  # with HEADS and LAYERS, not tuned
HEADS = 4
LAYERS = 2
LAMBDA = 0.02  # weight of SIGReg (paper, section 3)
SLICES = 1024  # random directions of SIGReg (paper, appendix B)
N_PARAPHRASES = 8  # wordings averaged by embed_all, per configuration

STEPS = 20000  # control.py, 5 anchors: 4 to 19 % of two seeds matched at 5000, 61 to 100 % here
BATCH_SIZE = 512  # configurations per step: 1024 embeddings, as the paper's 2 + 2 views
LEARNING_RATE = 5e-4  # with WEIGHT_DECAY, the warmup and the cosine decay, from train.py
WEIGHT_DECAY = 0.05
CLIP = 1.0  # gradient norm; without it 2 seeds of 3 collapse with 2 + 2 views (paper, table 8)
SEED = 0


class Encoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.words = nn.Embedding(len(paraphrases.VOCAB), WIDTH)
        self.positions = nn.Embedding(paraphrases.T, WIDTH)
        block = nn.TransformerEncoderLayer(
            WIDTH, HEADS, 4 * WIDTH, dropout=0.0, activation="gelu", batch_first=True
        )
        self.blocks = nn.TransformerEncoder(block, LAYERS, enable_nested_tensor=False)
        self.head = nn.Linear(WIDTH, DIM)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.words(tokens) + self.positions.weight  # (B, T, WIDTH)
        x = self.blocks(x, src_key_padding_mask=tokens == paraphrases.PAD)  # (B, T, WIDTH)
        return self.head(x[:, 0])  # CLS token, (B, DIM)


def sigreg(z: torch.Tensor) -> torch.Tensor:
    """Epps-Pulley distance of z (N, DIM) to N(0, I), averaged over random directions."""
    directions = torch.randn(z.shape[1], SLICES, device=z.device)
    directions = directions / directions.norm(dim=0)  # (DIM, SLICES), unit columns
    t = torch.linspace(0, 3, 17, device=z.device)  # half of [-3, 3]: the integrand is even
    target = torch.exp(-0.5 * t**2)  # characteristic function of N(0, 1), also the weight
    x = (z @ directions).unsqueeze(2) * t  # (N, SLICES, 17)
    error = (x.cos().mean(dim=0) - target).square() + x.sin().mean(dim=0).square()
    return (2 * torch.trapezoid(error * target, t, dim=1) * z.shape[0]).mean()


def lejepa(z: torch.Tensor) -> torch.Tensor:
    """LeJEPA loss of V views of B configurations; z is (V, B, DIM)."""
    invariance = (z.mean(dim=0) - z).square().mean()  # each view predicts the mean view
    return invariance + LAMBDA * sigreg(z.flatten(0, 1))  # SIGReg on the V * B embeddings


@torch.no_grad()
def embed_all(model: Encoder) -> np.ndarray:
    """Mean embedding of N_PARAPHRASES wordings of each configuration."""
    rng = np.random.default_rng(0)  # fixed: every call must return the same embeddings
    device = next(model.parameters()).device
    embeddings = np.zeros((N_CONFIGS, DIM))
    for i in range(N_CONFIGS):
        config = configurations.decode(i)
        captions = [paraphrases.paraphrase(config, rng) for _ in range(N_PARAPHRASES)]
        tokens = torch.as_tensor(paraphrases.tokenize(captions))  # (N_PARAPHRASES, T)
        embeddings[i, :] = model(tokens.to(device)).mean(dim=0).cpu().numpy()
    return embeddings  # (N_CONFIGS, DIM)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out", default="checkpoints/text_jepa.pt")
    args = parser.parse_args()

    print(f"seed {args.seed}, held-out seed {dataset.HELD_OUT_SEED}")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    test_pool = dataset.held_out(dataset.HELD_OUT_SEED, dataset.N_HELD_OUT)
    train_pool = np.setdiff1d(np.arange(N_CONFIGS), test_pool)
    K = neighbours.kernel(train_pool)  # (len(train_pool), len(train_pool))

    model = Encoder().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=WEIGHT_DECAY
    )
    warmup = max(1, args.steps // 20)
    schedule = SequentialLR(
        optimizer,
        [
            LinearLR(optimizer, 0.01, total_iters=warmup),
            CosineAnnealingLR(optimizer, args.steps - warmup, args.learning_rate / 1000),
        ],
        [warmup],
    )
    for step in range(args.steps):
        chosen = rng.integers(len(train_pool), size=args.batch_size)
        moved = neighbours.draw(K, chosen, rng)  # view 2 shows a neighbour of view 1
        configs = train_pool[np.concatenate([chosen, moved])]  # (2B,)
        captions = [paraphrases.paraphrase(configurations.decode(i), rng) for i in configs]
        tokens = torch.as_tensor(paraphrases.tokenize(captions))  # (2B, T), view 1 then view 2
        z = model(tokens.to(device)).view(2, args.batch_size, DIM)  # (V, B, DIM)
        value = lejepa(z)
        optimizer.zero_grad()
        value.backward()
        nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        optimizer.step()
        schedule.step()
        if step % 100 == 0:
            print(f"step {step}: loss {value.item():.4f}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.out)
