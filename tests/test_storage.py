from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import configurations
import storage

CONFIG = (2, 0, 0, 0, 2)
VERSIONS = {"diffusion.pt": "abc"}


def test_record_writes_png_and_row(tmp_path: Path) -> None:
    db, folder = tmp_path / "db" / "storage.db", tmp_path / "images"
    image = np.full((64, 64, 3), 200, dtype=np.uint8)
    row = storage.record(db, folder, image, CONFIG, VERSIONS, True)
    (saved,) = storage.history(db)
    assert saved["id"] == row
    assert configurations.decode(saved["config"]) == CONFIG
    assert saved["versions"] == VERSIONS
    assert saved["checked"] is True and saved["accepted"] is None
    assert np.array_equal(np.asarray(Image.open(saved["path"])), image)


def test_review_empties_the_queue(tmp_path: Path) -> None:
    db = tmp_path / "storage.db"
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    first = storage.record(db, tmp_path, image, CONFIG, VERSIONS, True)
    second = storage.record(db, tmp_path, image, CONFIG, VERSIONS, False)
    assert [row["id"] for row in storage.pending(db)] == [second, first]
    storage.review(db, first, False, "Léa")
    assert [row["id"] for row in storage.pending(db)] == [second]
    reviewed = storage.history(db)[1]
    assert reviewed["accepted"] is False and reviewed["reviewer"] == "Léa"
    assert reviewed["reviewed"] >= reviewed["created"]


@pytest.mark.parametrize("generation", [1, 7])  # 1 is already reviewed, 7 does not exist
def test_review_rejects_bad_generation(tmp_path: Path, generation: int) -> None:
    db = tmp_path / "storage.db"
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    assert storage.record(db, tmp_path, image, CONFIG, VERSIONS, True) == 1
    storage.review(db, 1, True, "Léa")
    with pytest.raises(ValueError, match=str(generation)):
        storage.review(db, generation, True, "Léa")


def test_record_rejects_bad_config(tmp_path: Path) -> None:
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        _ = storage.record(
            tmp_path / "storage.db", tmp_path, image, (6, 0, 0, 0, 0), VERSIONS, True
        )
    assert list(tmp_path.glob("*.png")) == []
