"""Control before the diffusion: two seeds of the text JEPA must give the same embedding.

Trained on the same pairs (neighbours.py), two text JEPAs should be equal up to one rotation,
and equal to the spectral embedding of the kernel of those pairs (Balestriero & LeCun,
arXiv:2610.39302, theorem 1 and proposition 1). If two seeds of one modality do not agree,
the alignment with the image is out of reach
(docs/02_cadrage_metier_roi_architecture.tex, "Contrôles prévus avant la diffusion").
Run: uv run python text_jepa.py --seed 0 --out checkpoints/text_jepa_0.pt
     uv run python text_jepa.py --seed 1 --out checkpoints/text_jepa_1.pt
     uv run python control.py checkpoints/text_jepa_0.pt checkpoints/text_jepa_1.pt
"""

import argparse

import numpy as np
import torch

import alignment
import configurations
import dataset
import neighbours
import text_jepa

N_CONFIGS = configurations.N_CONFIGS
DIM = text_jepa.DIM

# 5 is the base size of the symmetry group, enough on the exact embedding only; on learned
# embeddings anchors.py measures 54 to 69 % of the configurations matched with 6 anchors and
# 87 to 96 % with 18, with no gain beyond
ANCHORS = 18
SEED = 0


def residual(X: np.ndarray, Y: np.ndarray) -> float:
    """Distance left by the best rotation of X onto Y: 0 if equal, 1 if nothing is shared."""
    X = X - X.mean(axis=0)
    Y = Y - Y.mean(axis=0)
    X, Y = X / np.linalg.norm(X), Y / np.linalg.norm(Y)  # (N, k), unit Frobenius norm
    # for whitened embeddings this is E|f - Q g|^2 / 2k of arXiv:2611.16182, proposition 1
    return float(np.sum((X @ alignment.procrustes(X, Y) - Y) ** 2) / 2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoints", nargs=2)
    parser.add_argument("--anchors", type=int, default=ANCHORS)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    print(f"seed {args.seed}, held-out seed {dataset.HELD_OUT_SEED}")
    rng = np.random.default_rng(args.seed)

    test_pool = dataset.held_out(dataset.HELD_OUT_SEED, dataset.N_HELD_OUT)
    train_pool = np.setdiff1d(np.arange(N_CONFIGS), test_pool)
    K = neighbours.kernel(train_pool)
    values = np.sort(np.linalg.eigvalsh(K))[::-1]
    print(
        f"kernel: eigenvalue {DIM} is {values[DIM]:.4f}, eigenvalue {DIM + 1} is "
        f"{values[DIM + 1]:.4f}"
    )
    theory = neighbours.spectral(K, DIM)  # (len(train_pool), DIM)

    embeddings = []
    for path in args.checkpoints:
        model = text_jepa.Encoder()
        model.load_state_dict(torch.load(path, map_location="cpu"))
        embeddings.append(text_jepa.embed_all(model))  # (N_CONFIGS, DIM)
        print(
            f"{path} against the theory: residual "
            f"{residual(embeddings[-1][train_pool], theory):.3f}"
        )
    first, second = embeddings
    print(f"seed against seed: residual {residual(first[train_pool], second[train_pool]):.3f}")

    # the pipeline does not know which row of one is which row of the other
    truth = rng.permutation(N_CONFIGS)  # row i of first[truth] <-> row truth[i] of second
    held_out = np.isin(truth, test_pool)
    for m in (0, args.anchors):
        configs = alignment.base_anchors(m, rng).astype(int)
        anchors = np.stack([np.argsort(truth)[configs], configs], axis=1)  # (m, 2)
        # a learned embedding is not exactly whitened, and match assumes a pure rotation
        found = (
            alignment.match(alignment.whiten(first[truth]), alignment.whiten(second), anchors, rng)
            == truth
        )
        print(
            f"seed against seed, {m} anchors: {found.mean():.1%} of the configurations "
            f"matched, {found[held_out].mean():.1%} of the held-out ones"
        )
