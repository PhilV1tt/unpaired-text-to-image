"""E3: how many anchors the pair-free matching needs, and whether their choice matters.

For each number of anchors, drawn at random or as bases (alignment.base_anchors), the image
rows of the training configurations are shuffled and matched to the text rows. The score is
the share of the configurations that are not anchors and get their own text. One line per
setting: mean, standard deviation, minimum and maximum over the draws.
Run: uv run python anchors.py --text checkpoints/text_jepa_1.pt [--draws 20] [--data ...]
"""

import argparse

import numpy as np
import torch

import alignment
import configurations
import dataset
import image_jepa
import text_jepa

DATA = "/data/personal/datasets/mpi3d/mpi3d_real.npz"  # see data/MANIFEST.md
ANCHORS = [0, 6, 12, 18, 24, 36]
DRAWS = 20
SEED = 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=DATA)
    parser.add_argument("--text", default="checkpoints/text_jepa.pt")
    parser.add_argument("--draws", type=int, default=DRAWS)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    print(f"seed {args.seed}, held-out seed {dataset.HELD_OUT_SEED}, {args.draws} draws")
    rng = np.random.default_rng(args.seed)

    models = {}
    for name, model, path in [
        ("text", text_jepa.Encoder(), args.text),
        ("image", image_jepa.Encoder(), "checkpoints/image_jepa.pt"),
    ]:
        model.load_state_dict(torch.load(path, map_location="cpu"))
        models[name] = model.eval()

    test_pool = dataset.held_out(dataset.HELD_OUT_SEED, dataset.N_HELD_OUT)
    train_pool = np.setdiff1d(np.arange(configurations.N_CONFIGS), test_pool)
    text = text_jepa.embed_all(models["text"])[train_pool]  # (N, DIM)
    image = image_jepa.embed_all(models["image"], dataset.load(args.data))[train_pool]  # (N, DIM)
    n = len(train_pool)
    row = {int(c): i for i, c in enumerate(train_pool)}  # configuration -> row

    for kind in ["base", "random"]:
        for m in ANCHORS:
            scores = []
            for _ in range(args.draws):
                truth = rng.permutation(n)  # image row i <-> text row truth[i]
                if kind == "base":
                    labelled = []  # text rows
                    while len(labelled) < m:
                        group = [int(c) for c in alignment.base_anchors(6, rng)]
                        if all(c in row for c in group):  # a whole group in the training pool
                            labelled += [row[c] for c in group if row[c] not in labelled]
                    labelled = np.array(labelled[:m], dtype=int)
                else:
                    labelled = rng.choice(n, m, replace=False)
                assert len(labelled) == m, f"{len(labelled)} anchors drawn, {m} asked"
                anchors = np.stack([np.argsort(truth)[labelled], labelled], axis=1)  # (m, 2)
                perm = alignment.match(
                    alignment.whiten(image[truth]), alignment.whiten(text), anchors, rng
                )
                free = np.setdiff1d(np.arange(n), anchors[:, 0])  # images that are not anchors
                scores.append(np.mean(perm[free] == truth[free]))
            scores = np.array(scores)
            print(
                f"{kind} anchors, {m}: mean {scores.mean():.3f}, std {scores.std(ddof=1):.3f}, "
                f"min {scores.min():.3f}, max {scores.max():.3f}",
                flush=True,
            )
