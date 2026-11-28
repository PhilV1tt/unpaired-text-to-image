"""MPI3D-real images: rows, views of one configuration, held-out configurations.

Layout from github.com/rr-learning/disentanglement_dataset: key "images", uint8
(1036800, 64, 64, 3), row-major over the 5 factors of configurations.FACTORS,
then the horizontal and vertical arm positions. See data/MANIFEST.md.
"""

import struct
import zipfile

import numpy as np

import configurations

SHAPE = configurations.SHAPE
N_CONFIGS = configurations.N_CONFIGS
N_POSITIONS = 40  # values of each arm axis
N_VIEWS = N_POSITIONS**2  # photos per configuration
HELD_OUT_SEED = 0  # every training script uses the same split, or the test leaks
N_HELD_OUT = 65  # 10 % of the 648 configurations


def load(path: str) -> np.ndarray:
    """Memory-map the images of the npz, without reading them into RAM."""
    info = zipfile.ZipFile(path).getinfo("images.npy")
    if info.compress_type != zipfile.ZIP_STORED:
        raise ValueError(f"{path}: images.npy is compressed, it cannot be memory-mapped")
    with open(path, "rb") as f:
        f.seek(info.header_offset + 26)  # name and extra lengths of the zip local header
        name, extra = struct.unpack("<HH", f.read(4))
        f.seek(name + extra, 1)
        version = np.lib.format.read_magic(f)
        if version != (1, 0):
            raise ValueError(f"{path}: images.npy has npy version {version}, expected (1, 0)")
        shape, _, dtype = np.lib.format.read_array_header_1_0(f)
        return np.memmap(path, dtype, "r", f.tell(), shape)  # (N, 64, 64, 3) uint8


def image_index(config_index: int, horizontal: int, vertical: int) -> int:
    """Row of the photo of one configuration at one arm position."""
    if not 0 <= config_index < N_CONFIGS:
        raise ValueError(f"config_index {config_index} is outside [0, {N_CONFIGS - 1}]")
    for name, a in [("horizontal", horizontal), ("vertical", vertical)]:
        if not 0 <= a < N_POSITIONS:
            raise ValueError(f"{name} = {a} is outside [0, {N_POSITIONS - 1}]")
    return config_index * N_VIEWS + horizontal * N_POSITIONS + vertical


def normalize(images: np.ndarray) -> np.ndarray:
    """uint8 (B, 64, 64, 3) -> float32 (B, 3, 64, 64) in [-1, 1]."""
    return images.transpose(0, 3, 1, 2).astype(np.float32) / 127.5 - 1


def denormalize(images: np.ndarray) -> np.ndarray:
    """float32 (B, 3, 64, 64) in [-1, 1] -> uint8 (B, 64, 64, 3)."""
    pixels = np.rint((images + 1) * 127.5).clip(0, 255).astype(np.uint8)
    return pixels.transpose(0, 2, 3, 1)


def views(
    images: np.ndarray,
    config_index: np.ndarray,
    neighbour_index: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """A photo of each configuration and a photo of its neighbour, at two arm positions."""
    config_index, neighbour_index = np.asarray(config_index), np.asarray(neighbour_index)  # (B,)
    first = rng.integers(N_VIEWS, size=config_index.shape)
    second = (first + rng.integers(1, N_VIEWS, size=config_index.shape)) % N_VIEWS
    # each is (B, 64, 64, 3)
    return images[config_index * N_VIEWS + first], images[neighbour_index * N_VIEWS + second]


def held_out(seed: int, n: int) -> np.ndarray:
    """n configuration indices kept out of all training, text and image."""
    if not 0 <= n <= N_CONFIGS - max(SHAPE):
        raise ValueError(f"n = {n} is outside [0, {N_CONFIGS - max(SHAPE)}]")
    rng = np.random.default_rng(seed)
    configs = np.array([configurations.decode(i) for i in range(N_CONFIGS)])  # (N_CONFIGS, 5)
    while True:  # redraw until every value of every factor is left in training
        test = rng.choice(N_CONFIGS, n, replace=False)
        train = np.delete(configs, test, axis=0)
        if all(len(np.unique(train[:, k])) == SHAPE[k] for k in range(len(SHAPE))):
            return np.sort(test)  # (n,)
