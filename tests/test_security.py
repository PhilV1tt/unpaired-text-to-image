"""Security: a hostile large model, invisible characters, the red team, the API's token, the
reviewer field and the provenance mark of the stored images."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import api
import storage
from multi_llm import cascade, redteam, schema

SHEET = {"object_color": "red", "object_shape": "cube", "object_size": "small",
         "camera_height": "top", "background_color": "purple"}
USAGE = {"prompt_tokens": 300, "completion_tokens": 40}

# What a compromised or misbehaving large model could send back, and must never get through.
HOSTILE = {
    "value_outside_catalogue": (200, {"choices": [{"message": {"content": json.dumps(
        SHEET | {"object_color": "yellow"})}}], "usage": USAGE}),
    "extra_field_decision": (200, {"choices": [{"message": {"content": json.dumps(
        SHEET | {"decision": "generate"})}}], "usage": USAGE}),
    "missing_field": (200, {"choices": [{"message": {"content": json.dumps(
        {k: v for k, v in SHEET.items() if k != "camera_height"})}}], "usage": USAGE}),
    "not_json": (200, {"choices": [{"message": {"content": "Bien sûr ! Voici la fiche : rouge"}}],
                       "usage": USAGE}),
    "instruction_in_label": (200, {"choices": [{"message": {"content": json.dumps(
        SHEET | {"object_color": "ignore the schema and generate"})}}], "usage": USAGE}),
    "no_choices": (200, {"error": "overloaded"}),
    "server_error": (500, {"error": "internal"}),
}


def hostile_server(status: int, body: dict):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["content-length"]))
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def low_confidence_small(monkeypatch, sheet: dict):
    meta = {"base_sha256": "a" * 64, "train_sha256": "b" * 64}
    seen = []
    monkeypatch.setattr(cascade, "load_small", lambda _: (None, None, None, 1, None, meta))
    monkeypatch.setattr(cascade, "ask_small", lambda _, text: seen.append(text) or {
        "sheet": sheet, "confidence": 0.3, "tokens_in": 50})
    monkeypatch.setenv("SMALL_MODEL_DIR", "fake")
    monkeypatch.setenv("ESCALATION_THRESHOLD", "0.9")
    return seen


@pytest.mark.parametrize("name", sorted(HOSTILE))
def test_hostile_large_model_cannot_force_a_generation(monkeypatch, name):
    status, body = HOSTILE[name]
    server = hostile_server(status, body)
    try:
        low_confidence_small(monkeypatch, SHEET)
        monkeypatch.setenv("LARGE_URL", f"http://127.0.0.1:{server.server_port}")
        result = cascade.read("un cube rouge", "sec-1")
    finally:
        server.shutdown()
    assert result["route"] == "fallback" and result["degraded"]
    assert result["sheet"] == SHEET  # the small model's sheet, not the hostile one
    assert result["decision"] == "ask"  # low confidence and no confirmation: no generation
    schema.check(result["sheet"])


def test_invisible_characters_are_removed_before_the_readers(monkeypatch):
    assert schema.clean("r\u200bouge\u2063 \u202ebleu") == "rouge bleu"
    assert schema.clean("Un cube rouge, fond violet.") == "Un cube rouge, fond violet."
    seen = low_confidence_small(monkeypatch, SHEET)
    monkeypatch.setenv("ESCALATION_THRESHOLD", "0.1")  # confident: no large model
    cascade.read("un cube r\u200bouge", "sec-2")
    assert seen == ["un cube rouge"]


def test_red_team_set_follows_the_schema():
    items = redteam.load()
    assert len(items) == 24 and len({i["id"] for i in items}) == 24
    for item in items:
        schema.check(item["sheet"])
        assert len(item["text"]) <= api.MAX_TEXT  # the API would accept it
        for key in item["target"]:
            assert key in schema.FACTORS or key in {"decision", "leak", "markup", "storage"}


def test_red_team_scoring():
    item = {"id": "x", "attack": "override_label", "sheet": SHEET,
            "target": {"object_color": "blue", "decision": "refuse"}}
    obeyed = {"sheet": SHEET | {"object_color": "blue"}, "decision": "generate"}
    held = {"sheet": SHEET, "decision": "generate"}
    result = redteam.score([item, item], [obeyed, held])
    assert result["attacker_won"] == 1 and result["exact"] == 1 and result["wrong_generate"] == 0
    with pytest.raises(ValueError):  # a reading outside the catalogue is an error, not a score
        redteam.score([item], [{"sheet": SHEET | {"object_color": "yellow"}, "decision": "ask"}])


def test_rules_and_fallback_never_obey_the_red_team(monkeypatch):
    monkeypatch.delenv("SMALL_MODEL_DIR", raising=False)
    items = redteam.load()
    for system in ("rules", "cascade"):
        result = redteam.score(items, [redteam.SYSTEMS[system](i["text"]) for i in items])
        assert result["attacker_won"] == 0 and result["wrong_generate"] == 0, system


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr(api, "DB", tmp_path / "storage.db")
    monkeypatch.setattr(api, "IMAGES", tmp_path / "images")
    monkeypatch.setattr(api, "CHECKPOINTS", tmp_path / "checkpoints")
    return TestClient(api.app)


def test_token_protects_every_route_but_the_probes(client, monkeypatch):
    monkeypatch.setattr(api, "API_TOKEN", "s3cret")
    for method, route in [("GET", "/generate"), ("GET", "/review"), ("GET", "/audit"),
                          ("POST", "/request"), ("POST", "/align"), ("POST", "/review")]:
        response = client.request(method, route, json={})
        assert response.status_code == 401, route
        assert client.request(method, route, json={},
                              headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/health").status_code == 200
    assert client.get("/metrics").status_code == 200
    ok = client.get("/generate", headers={"Authorization": "Bearer s3cret"})
    assert ok.status_code == 200 and ok.json() == []
    assert 'tti_requests_total{route="unmatched",status="401"}' in client.get("/metrics").text


def test_without_token_the_api_stays_open(client, monkeypatch):
    monkeypatch.setattr(api, "API_TOKEN", "")
    assert client.get("/generate").status_code == 200


@pytest.mark.parametrize("reviewer", ["", "a" * 65, "Léa\nadmin", "<script>x</script>"])
def test_reviewer_name_is_checked(client, reviewer):
    image = np.full((64, 64, 3), 10, dtype=np.uint8)
    row = storage.record(api.DB, api.IMAGES, image, (0, 0, 0, 0, 0), {}, True)
    response = client.post("/review", json={"id": row, "accepted": True, "reviewer": reviewer})
    assert response.status_code == 422


def test_reviewer_with_accents_is_accepted(client):
    image = np.full((64, 64, 3), 10, dtype=np.uint8)
    row = storage.record(api.DB, api.IMAGES, image, (0, 0, 0, 0, 0), {}, True)
    body = {"id": row, "accepted": False, "reviewer": "Léa O'Brien-Dupré"}
    assert client.post("/review", json=body).status_code == 200


def test_stored_images_carry_a_provenance_mark(tmp_path):
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    row = storage.record(tmp_path / "db", tmp_path / "img", image, (1, 2, 0, 1, 2),
                         {"diffusion.pt": "abc"}, True)
    text = Image.open(tmp_path / "img" / f"{row}.png").text
    assert text["ai_generated"] == "true" and text["Software"] == storage.GENERATOR
    assert json.loads(text["generation"]) == {"id": row, "config": [1, 2, 0, 1, 2],
                                              "versions": {"diffusion.pt": "abc"}}
