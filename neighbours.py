"""Positive pairs of both JEPAs: a view shows the configuration or one of its neighbours.

Each factor has a graph on its values and a view crosses an edge with a small probability.
With pairs of one same configuration the kernel is the identity and every whitened embedding
is optimal (arXiv:2611.16182, lemma 1). With a gap after its k-th eigenvalue, the optimum is
its top k eigenvectors, up to one rotation (Balestriero & LeCun, arXiv:2610.39302,
proposition 1). GRAPHS and EPS are a modelling hypothesis, those of anchor_test.py
(docs/02_cadrage_metier_roi_architecture.tex, "Vérifications faites avant de coder").
"""

import numpy as np

import configurations

FACTORS = configurations.FACTORS
SHAPE = configurations.SHAPE

GRAPHS = {  # edges between the values of a factor, in the order of FACTORS
    "object_color": "cycle",
    "object_shape": "complete",
    "object_size": "complete",
    "camera_height": "path",
    "background_color": "complete",
}
EPS = {  # probability of one edge (cycle, path) or of leaving the value (complete)
    "object_color": 0.05,
    "object_shape": 0.15,
    "object_size": 0.10,
    "camera_height": 0.20,
    "background_color": 0.08,
}
GAP = 1e-9  # two eigenvalues closer than this are equal


def kernel(pool: np.ndarray) -> np.ndarray:
    """Probability that a view of configuration pool[a] shows pool[b]; a view stays in pool."""
    K = np.ones((1, 1))
    for name, n in zip(FACTORS, SHAPE, strict=True):
        i, j = np.indices((n, n))
        if GRAPHS[name] == "cycle":
            F = EPS[name] * np.isin((i - j) % n, [1, n - 1])
        elif GRAPHS[name] == "path":
            F = EPS[name] * (abs(i - j) == 1)
        elif GRAPHS[name] == "complete":
            F = EPS[name] / (n - 1) * (i != j)
        else:
            raise ValueError(f"{name}: graph {GRAPHS[name]!r} is not cycle, path or complete")
        F[i == j] = 1 - F.sum(axis=1)  # the view keeps the value
        if F.min() < 0:
            raise ValueError(f"{name}: eps = {EPS[name]} moves a value with probability above 1")
        K = np.kron(K, F)  # row-major over the factors, as configurations.encode
    K = K[np.ix_(pool, pool)]  # (N_CONFIGS, N_CONFIGS) -> (len(pool), len(pool))
    # a move out of the pool is cancelled: K stays symmetric with rows that sum to 1, so the
    # pairs are symmetric and both views are uniform over the pool, as proposition 1 assumes
    K[np.diag_indices_from(K)] += 1 - K.sum(axis=1)
    return K


def draw(K: np.ndarray, rows: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """For each a in rows, one index b drawn with probability K[a, b]."""
    cumulative = np.cumsum(K[rows], axis=1)  # (B, len(K))
    drawn = (rng.random((len(rows), 1)) >= cumulative).sum(axis=1)  # (B,)
    return np.minimum(drawn, len(K) - 1)  # a row can sum to 1 - 1e-16


def spectral(K: np.ndarray, k: int) -> np.ndarray:
    """Embedding that a whitened JEPA of dimension k learns from K, up to one rotation."""
    values, vectors = np.linalg.eigh(K)
    values, vectors = values[::-1], vectors[:, ::-1]  # decreasing; the first vector is constant
    if not values[k] - values[k + 1] > GAP:
        raise ValueError(
            f"k = {k}: eigenvalues {k} and {k + 1} are {values[k]:.6f} and {values[k + 1]:.6f}, "
            "without a gap between them the embedding is not unique up to a rotation"
        )
    return vectors[:, 1 : k + 1] * np.sqrt(len(K))  # (len(K), k), mean 0 and covariance I
