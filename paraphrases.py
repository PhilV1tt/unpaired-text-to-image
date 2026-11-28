"""Text sheets: a paraphrase grammar over the configurations, its vocabulary and its tokenizer.

A wording is three clauses (object, camera, background) in a random order.
configurations.caption is the wording made of the first choice of each clause, in that order.
"""

import numpy as np

import configurations

OBJECT = [
    "a {size} {color} {shape}",
    "the {color} {shape} of {size} size",
    "a {shape} that is {size} and {color}",
]
SIZE = {"small": ["small", "little", "tiny"], "large": ["large", "big", "huge"]}
CAMERA = {
    "top": ["camera at the top", "seen from above", "high camera"],
    "center": ["camera at the center", "seen from the middle", "camera at mid height"],
    "bottom": ["camera at the bottom", "seen from below", "low camera"],
}
# the background clause always says background or backdrop: "sea green" is never the object's green
BACKGROUND = [
    "on a {background} background",
    "in front of a {background} backdrop",
    "the background is {background}",
]


def words(text: str) -> list[str]:
    return text.replace(",", "").split()


texts = OBJECT + BACKGROUND
texts += [text for group in (SIZE, CAMERA) for choices in group.values() for text in choices]
texts += [value for values in configurations.FACTORS.values() for value in values]
VOCAB = ["<pad>", "<cls>"] + sorted({w for text in texts for w in words(text) if "{" not in w})
INDEX = {word: i for i, word in enumerate(VOCAB)}
PAD, CLS = 0, 1
T = 20  # tokens per caption: CLS and the 19 words of the longest wording


def paraphrase(config: tuple[int, ...], rng: np.random.Generator) -> str:
    """One random wording of a configuration, naming its five attributes."""
    configurations.check(config)
    color, shape, size, camera, background = (
        values[a] for values, a in zip(configurations.FACTORS.values(), config, strict=True)
    )
    clauses = [
        rng.choice(OBJECT).format(size=rng.choice(SIZE[size]), color=color, shape=shape),
        rng.choice(CAMERA[camera]),
        rng.choice(BACKGROUND).format(background=background),
    ]
    return ", ".join(clauses[i] for i in rng.permutation(3))


def tokenize(captions: list[str]) -> np.ndarray:
    """Captions -> word indices (B, T): CLS, the words, then PAD."""
    tokens = np.full((len(captions), T), PAD, dtype=np.int64)
    tokens[:, 0] = CLS
    for i, text in enumerate(captions):
        ids = []
        for word in words(text):
            if word not in INDEX:
                raise ValueError(f"caption {text!r}: word {word!r} is not in the vocabulary")
            ids.append(INDEX[word])
        if len(ids) > T - 1:
            raise ValueError(f"caption {text!r} has {len(ids)} words, more than {T - 1}")
        tokens[i, 1 : 1 + len(ids)] = ids
    return tokens
