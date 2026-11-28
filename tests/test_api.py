from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

import api
import storage

CONFIG = (2, 0, 0, 0, 2)


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr(api, "DB", tmp_path / "storage.db")
    monkeypatch.setattr(api, "IMAGES", tmp_path / "images")
    monkeypatch.setattr(api, "CHECKPOINTS", tmp_path / "checkpoints")  # empty: no model
    return TestClient(api.app)


@pytest.mark.parametrize("config", [[0, 0, 0], [6, 0, 0, 0, 0], [0, 0, 0, 0, -1]])
def test_generate_rejects_bad_config(client: TestClient, config: list[int]) -> None:
    response = client.post("/generate", json={"config": config, "n": 1})
    assert response.status_code == 422
    assert str(tuple(config)) in response.json()["detail"]  # the message of configurations.check


@pytest.mark.parametrize("body", [{"config": CONFIG, "n": 0}, {"config": "red cone"}, {}])
def test_generate_rejects_bad_body(client: TestClient, body: dict) -> None:
    assert client.post("/generate", json=body).status_code == 422


@pytest.mark.parametrize(
    ("method", "route", "body"),
    [
        ("POST", "/generate", {"config": CONFIG}),
        ("POST", "/align", {"anchors": 5}),
        ("GET", "/audit", None),
    ],
)
def test_missing_checkpoint_gives_503(
    client: TestClient, method: str, route: str, body: dict | None
) -> None:
    response = client.request(method, route, json=body)
    assert response.status_code == 503
    assert "text_jepa.pt is missing" in response.json()["detail"]


def test_review_end_to_end(client: TestClient) -> None:
    image = np.full((64, 64, 3), 200, dtype=np.uint8)
    row = storage.record(api.DB, api.IMAGES, image, CONFIG, {"diffusion.pt": "abc"}, True)
    assert [r["id"] for r in client.get("/review").json()] == [row]
    assert client.get(f"/generate/{row}").headers["content-type"] == "image/png"

    decision = {"id": row, "accepted": True, "reviewer": "Léa"}
    assert client.post("/review", json=decision).status_code == 200
    assert client.get("/review").json() == []
    (saved,) = client.get("/generate").json()
    assert saved["accepted"] is True and saved["reviewer"] == "Léa"

    again = client.post("/review", json=decision)  # one decision per image
    assert again.status_code == 404
    assert f"generation {row}" in again.json()["detail"]
    assert client.get("/generate/99").status_code == 404


def test_timeout_gives_504(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api, "TIMEOUT", 0)
    response = client.get("/review")
    assert response.status_code == 504
    assert "/review" in response.json()["detail"]
