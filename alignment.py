"""Alignment of image and text embeddings without pairs, and audit of the catalogue symmetries.

Seeded Wasserstein-Procrustes (Grave et al. 2019), validated on the exact embedding in
docs/02_cadrage_metier_roi_architecture.tex ("Vérifications faites avant de coder").
"""

import itertools

import numpy as np
from scipy.optimize import linear_sum_assignment, quadratic_assignment
from scipy.spatial.distance import cdist

import configurations
import geometry

SHAPE = configurations.SHAPE
N_CONFIGS = configurations.N_CONFIGS
STARTS = 5  # randomised starts of the FAQ solver
ROUNDS = 5  # rounds of Procrustes + Hungarian refinement


def procrustes(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """R in O(k) minimising ||X R - Y||_F."""
    U, _, Vt = np.linalg.svd(X.T @ Y)  # X and Y are (N, k), X.T @ Y is (k, k)
    return U @ Vt


def match(
    image_embeddings: np.ndarray,
    text_embeddings: np.ndarray,
    anchors: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Permutation perm with image i <-> text perm[i]; anchors is (m, 2) known (image, text)."""
    if image_embeddings.shape != text_embeddings.shape:
        raise ValueError(
            f"image embeddings {image_embeddings.shape} and "
            f"text embeddings {text_embeddings.shape} have different shapes"
        )
    # a Gram matrix does not see the unknown rotation: (X R)(X R)^T = X X^T
    gram_image = image_embeddings @ image_embeddings.T  # (N, N)
    gram_text = text_embeddings @ text_embeddings.T  # (N, N)
    options = {"maximize": True, "P0": "randomized", "partial_match": anchors, "rng": rng}
    starts = [
        quadratic_assignment(gram_image, gram_text, method="faq", options=options)
        for _ in range(STARTS)
    ]
    perm = max(starts, key=lambda start: start.fun).col_ind
    for _ in range(ROUNDS):
        R = procrustes(image_embeddings, text_embeddings[perm])
        cost = cdist(image_embeddings @ R, text_embeddings, "sqeuclidean")  # (N, N)
        cost[anchors[:, 0]] = np.inf  # an anchored image can only take its own text
        cost[anchors[:, 0], anchors[:, 1]] = 0
        _, perm = linear_sum_assignment(cost)
    return perm


def whiten(embeddings: np.ndarray) -> np.ndarray:
    """Centred embeddings with identity covariance; a rotation of the input rotates the output."""
    X = embeddings - embeddings.mean(axis=0)
    values, vectors = np.linalg.eigh(X.T @ X / len(X))  # (k,), (k, k)
    return X @ vectors / np.sqrt(values) @ vectors.T  # (N, k)


def base_anchors(m: int, rng: np.random.Generator) -> np.ndarray:
    """m configuration indices; the first ones have pairwise distinct values on every factor."""
    values = [rng.permutation(n) for n in SHAPE]
    # a factor with fewer values than anchors cycles through all of them
    base = [configurations.encode(tuple(v[i % len(v)] for v in values)) for i in range(min(m, 6))]
    if m <= len(base):
        return np.array(base)
    # past the base, more anchors only add pairs to fit the rotation: any other configuration
    others = rng.permutation(np.setdiff1d(np.arange(N_CONFIGS), base))[: m - len(base)]
    return np.concatenate([base, others])


def audit(embeddings: np.ndarray) -> dict[str, list[tuple[int, int]]]:
    """Per factor, the pairs of values that a relabelling keeping every distance maps together."""
    if len(embeddings) != N_CONFIGS:
        raise ValueError(f"{len(embeddings)} embeddings, expected {N_CONFIGS} (one per config)")
    dist = geometry.distance_matrix(embeddings)  # (N_CONFIGS, N_CONFIGS)
    index = np.arange(N_CONFIGS).reshape(SHAPE)
    confused = {}
    # one factor at a time: a symmetry that exchanges two factors is not searched
    for axis, name in enumerate(configurations.FACTORS):
        pairs = set()
        for relabel in itertools.permutations(range(SHAPE[axis])):
            moved = np.take(index, relabel, axis=axis).ravel()  # (N_CONFIGS,) configuration indices
            if np.allclose(dist[moved][:, moved], dist):
                pairs.update((a, b) for a, b in enumerate(relabel) if a < b)
        confused[name] = sorted(pairs)
    return confused
