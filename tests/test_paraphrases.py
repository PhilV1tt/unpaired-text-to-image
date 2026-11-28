import numpy as np
import pytest

from configurations import N_CONFIGS, caption, decode
from paraphrases import CLS, PAD, VOCAB, T, paraphrase, tokenize


def test_paraphrase_names_one_configuration() -> None:
    rng = np.random.default_rng(0)
    owner: dict[str, int] = {}
    for i in range(N_CONFIGS):
        for _ in range(30):
            assert owner.setdefault(paraphrase(decode(i), rng), i) == i  # no wording fits two


def test_paraphrase_has_many_wordings_and_the_caption() -> None:
    rng = np.random.default_rng(0)
    config = (1, 3, 0, 1, 1)  # green hexagonal prism on sea green: the longest wordings
    wordings = {paraphrase(config, rng) for _ in range(5000)}
    assert len(wordings) > 100
    assert caption(config) in wordings
    tokens = tokenize(sorted(wordings))
    assert (tokens[:, -1] != PAD).any()  # the longest wording fills T, no wasted column


def test_tokenize() -> None:
    tokens = tokenize([caption(decode(i)) for i in range(N_CONFIGS)])
    assert tokens.shape == (N_CONFIGS, T) and tokens.dtype == np.int64
    assert (tokens[:, 0] == CLS).all()
    assert len(np.unique(tokens, axis=0)) == N_CONFIGS
    words = [VOCAB[i] for i in tokens[0] if i != PAD]
    assert " ".join(words[1:]) == caption(decode(0)).replace(",", "")


@pytest.mark.parametrize("text", ["a small red dodecahedron", "a small red cone " * 5])
def test_tokenize_rejects_bad_caption(text: str) -> None:
    with pytest.raises(ValueError):
        _ = tokenize([text])


def test_paraphrase_rejects_bad_config() -> None:
    with pytest.raises(ValueError):
        _ = paraphrase((6, 0, 0, 0, 0), np.random.default_rng(0))
