import itertools

import numpy as np
from scipy.stats import ortho_group

import geometry
from alignment import audit, base_anchors, match, procrustes, whiten
from configurations import FACTORS, N_CONFIGS, SHAPE, decode

SEED = 0
# one weight per factor: with equal weights, two factors with as many values can be exchanged
# (object_color and object_shape), and no set of 5 anchors removes that symmetry
WEIGHTS = np.repeat([1.0, 1.2, 1.4, 1.6, 1.8], SHAPE)  # (SUM(SHAPE),)


def test_procrustes_recovers_rotation() -> None:
    rng = np.random.default_rng(SEED)
    X = rng.standard_normal((50, 8))
    R = ortho_group.rvs(8, random_state=rng)
    assert np.allclose(procrustes(X, X @ R), R)


def test_base_anchors() -> None:
    configs = [decode(i) for i in base_anchors(5, np.random.default_rng(SEED))]
    for values, n in zip(zip(*configs, strict=True), SHAPE, strict=True):
        assert len(set(values)) == min(5, n)  # all distinct, or every value of a small factor
    configs = [decode(i) for i in base_anchors(18, np.random.default_rng(SEED))]
    assert len(set(configs)) == 18
    for values, n in zip(zip(*configs[6:12], strict=True), SHAPE, strict=True):
        assert len(set(values)) == n  # the second group of 6 is a base too


def test_whiten() -> None:
    rng = np.random.default_rng(SEED)
    X = rng.standard_normal((200, 8)) * np.arange(1, 9)
    R = ortho_group.rvs(8, random_state=rng)
    assert np.allclose(np.cov(whiten(X).T, bias=True), np.eye(8))
    assert np.allclose(whiten(X @ R), whiten(X) @ R)


def test_match_with_base_anchors() -> None:
    rng = np.random.default_rng(SEED)
    text = geometry.embed_all() * WEIGHTS  # (N_CONFIGS, SUM(SHAPE))
    truth = rng.permutation(N_CONFIGS)  # image i <-> text truth[i]
    image = (text @ ortho_group.rvs(text.shape[1], random_state=rng))[truth]
    configs = base_anchors(5, rng)
    anchors = np.stack([np.argsort(truth)[configs], configs], axis=1)  # (5, 2) image, text
    assert np.array_equal(match(image, text, anchors, rng), truth)


def test_match_without_anchors_is_wrong() -> None:
    rng = np.random.default_rng(SEED)
    text = geometry.embed_all() * WEIGHTS
    truth = rng.permutation(N_CONFIGS)
    image = (text @ ortho_group.rvs(text.shape[1], random_state=rng))[truth]
    perm = match(image, text, np.empty((0, 2), dtype=int), rng)
    # the catalogue is symmetric: the matching lands on a relabelling of the values
    assert np.mean(perm == truth) < 0.05
    assert np.allclose(text[perm] @ text[perm].T, text[truth] @ text[truth].T)


def test_audit() -> None:
    embeddings = geometry.embed_all()
    embeddings[:, 0] *= 2  # the first object_color is now further from the five others
    confused = audit(embeddings)
    assert confused["object_color"] == list(itertools.combinations(range(1, 6), 2))
    for name, n in list(zip(FACTORS, SHAPE, strict=True))[1:]:
        assert confused[name] == list(itertools.combinations(range(n), 2))
