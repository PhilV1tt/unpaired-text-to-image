# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib", "numpy", "scipy"]
# [tool.uv]
# exclude-newer = "2026-11-29T00:00:00Z"
# ///
"""Figures of docs/03_demarche_experimentale.tex and of the course, from the files in docs/data.

docs/data holds the embeddings of the 648 configurations by the trained encoders (648, 32), the
training logs and the logs of anchors.py, all copied from the training machines.
Run: cd docs && uv run figures.py   (writes docs/figures/*.pdf)
"""

import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import alignment  # noqa: E402
import configurations  # noqa: E402
import neighbours  # noqa: E402

DATA = Path(__file__).parent / "data"
OUT = Path(__file__).parent / "figures"
DIM = 32
BLUE, ORANGE, GREY = "#1b5e9e", "#d9822b", "#555555"

plt.rcParams.update(
    {
        "font.size": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
    }
)


def losses(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Steps and loss values printed by a training script."""
    rows = re.findall(r"step (\d+): loss ([\d.]+)", path.read_text())
    return np.array([int(s) for s, _ in rows]), np.array([float(v) for _, v in rows])


def smooth(values: np.ndarray, width: int) -> np.ndarray:
    return np.convolve(values, np.ones(width) / width, mode="valid")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    image = np.load(DATA / "image_embeddings.npy")  # (648, 32)
    text = np.load(DATA / "text_embeddings_1.npy")  # (648, 32)
    configs = np.array([configurations.decode(i) for i in range(configurations.N_CONFIGS)])

    # 1. spectrum of the neighbour kernel
    K = neighbours.kernel(np.arange(configurations.N_CONFIGS))
    values = np.sort(np.linalg.eigvalsh(K))[::-1]
    fig, ax = plt.subplots(figsize=(4.6, 2.4))
    ax.plot(np.arange(1, 81), values[1:81], ".", color=BLUE, markersize=4)
    ax.axvline(DIM + 0.5, color=GREY, linewidth=0.8, linestyle="--")
    ax.text(DIM + 1.5, values[1], f"dimension {DIM}", color=GREY, va="top")
    ax.set_xlabel("rang de la valeur propre (la valeur propre 1 est omise)")
    ax.set_ylabel("valeur propre du noyau")
    fig.savefig(OUT / "spectre_noyau.pdf")
    plt.close(fig)

    # 2. the two spaces, text rotated onto image with the true pairs; for each factor, the plane
    # that best separates its values in the image space (principal axes of the value means)
    X = image - image.mean(axis=0)
    Y = text - text.mean(axis=0)
    X, Y = X / np.linalg.norm(X), Y / np.linalg.norm(Y)
    Y = Y @ alignment.procrustes(Y, X)
    names = ["couleur de l'objet", "forme", "hauteur de caméra"]
    fig, ax = plt.subplots(2, 3, figsize=(6.6, 4.4))
    for col, (factor, name) in enumerate(zip([0, 1, 3], names, strict=True)):
        n_values = configurations.SHAPE[factor]
        means = np.stack([X[configs[:, factor] == v].mean(axis=0) for v in range(n_values)])
        _, _, plane = np.linalg.svd(means - means.mean(axis=0), full_matrices=False)
        for row, (Z, title) in enumerate([(X, "image"), (Y, "texte, après rotation")]):
            p = Z @ plane[:2].T  # (648, 2)
            ax[row, col].scatter(
                p[:, 0], p[:, 1], c=configs[:, factor], cmap="tab10", s=4, vmin=0, vmax=9
            )
            ax[row, col].set_title(f"{title}\n{name}", fontsize=8)
            ax[row, col].set_xticks([])
            ax[row, col].set_yticks([])
            ax[row, col].set_aspect("equal")
    fig.tight_layout()
    fig.savefig(OUT / "espaces.pdf")
    plt.close(fig)

    # 3. Gram matrices of the first 108 configurations (one object colour)
    limit = np.percentile(np.abs((X @ X.T)[:108, :108]), 99)
    fig, ax = plt.subplots(1, 2, figsize=(5.6, 2.9))
    for a, Z, title in [(ax[0], X, "image"), (ax[1], Y, "texte")]:
        a.imshow((Z @ Z.T)[:108, :108], cmap="RdBu_r", vmin=-limit, vmax=limit)
        a.set_title(f"matrice de Gram, {title}", fontsize=8)
        a.set_xticks([])
        a.set_yticks([])
    fig.savefig(OUT / "gram.pdf")
    plt.close(fig)

    # 4. anchors sweep
    logs = sorted(DATA.glob("anchors_*.log"))
    if logs:
        fig, ax = plt.subplots(1, len(logs), figsize=(2.9 * len(logs), 2.5), sharey=True)
        for a, log in zip(np.atleast_1d(ax), logs, strict=True):
            rows = re.findall(
                r"(base|random) anchors, (\d+): mean ([\d.]+), std ([\d.]+)", log.read_text()
            )
            for kind, colour, label in [
                ("base", BLUE, "en bases"),
                ("random", ORANGE, "au hasard"),
            ]:
                m = [int(r[1]) for r in rows if r[0] == kind]
                mean = np.array([float(r[2]) for r in rows if r[0] == kind])
                std = np.array([float(r[3]) for r in rows if r[0] == kind])
                a.errorbar(
                    m,
                    mean,
                    yerr=std,
                    color=colour,
                    marker="o",
                    markersize=3,
                    linewidth=1,
                    capsize=2,
                    label=f"ancres {label}",
                )
            a.set_title(f"encodeur texte, graine {log.stem[-1]}", fontsize=8)
            a.set_xlabel("nombre d'ancres")
            a.set_ylim(0, 1)
        np.atleast_1d(ax)[0].set_ylabel("part de configurations appariées")
        np.atleast_1d(ax)[0].legend(frameon=False)
        fig.savefig(OUT / "ancres.pdf")
        plt.close(fig)

    # 5. training losses
    fig, ax = plt.subplots(1, 2, figsize=(5.8, 2.3))
    for name, label, colour in [
        ("text_jepa_1", "encodeur texte", BLUE),
        ("image_jepa", "encodeur image", ORANGE),
    ]:
        steps, value = losses(DATA / f"{name}.log")
        ax[0].plot(steps[9:], smooth(value, 10), color=colour, linewidth=0.9, label=label)
    ax[0].set_yscale("log")
    ax[0].set_xlabel("pas")
    ax[0].set_ylabel("perte LeJEPA")
    ax[0].legend(frameon=False)
    for name, label, colour in [
        ("diffusion_32", "U-Net 32 canaux", BLUE),
        ("diffusion_64", "U-Net 64 canaux", ORANGE),
    ]:
        steps, value = losses(DATA / f"{name}.log")
        ax[1].plot(steps[49:], smooth(value, 50), color=colour, linewidth=0.9, label=label)
    ax[1].set_yscale("log")
    ax[1].set_xlabel("pas")
    ax[1].set_ylabel("perte de débruitage")
    ax[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "pertes.pdf")
    plt.close(fig)
    print("figures written to", OUT)
