"""HTTP API between the interface and the models (block 2): /align, /audit, /generate, /review.

Run: uv run uvicorn api:app --port 8000
"""

import asyncio
import functools
import hashlib
import importlib
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

import configurations
import storage

DB = Path("data/storage.db")
IMAGES = Path("data/generated")
CHECKPOINTS = Path("checkpoints")
DATA = Path("/data/personal/datasets/mpi3d/mpi3d_real.npz")  # on a Spark, see data/MANIFEST.md
TIMEOUT = 30  # s
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.mps.is_available() else "cpu"
GUIDANCE = 2.0

app = FastAPI()


class Alignment(BaseModel):
    anchors: int = Field(18, ge=1, le=64)  # images Léa labels by hand, three bases
    seed: int = 0


class Sheet(BaseModel):
    config: tuple[int, ...]  # one value index per factor, in the order of FACTORS
    n: int = Field(4, ge=1, le=16)


class Decision(BaseModel):
    id: int
    accepted: bool
    reviewer: str


@app.middleware("http")
async def timeout(request: Request, call_next):
    try:
        return await asyncio.wait_for(call_next(request), TIMEOUT)
    except TimeoutError:
        return JSONResponse({"detail": f"{request.url.path} took more than {TIMEOUT} s"}, 504)


def need(path: Path) -> Path:
    if not path.exists():
        raise HTTPException(503, f"{path} is missing")
    return path


@functools.cache
def load(name: str, cls: str) -> torch.nn.Module:
    """Model of checkpoints/<name>.pt, loaded once."""
    state = torch.load(need(CHECKPOINTS / f"{name}.pt"), map_location="cpu")
    model = getattr(importlib.import_module(name), cls)()
    model.load_state_dict(state)
    return model.eval().to(DEVICE)


@app.post("/align")
def align(body: Alignment) -> dict:
    """Match the image and text spaces, save the map that /generate uses."""
    text_model = load("text_jepa", "Encoder")
    image_model = load("image_jepa", "Encoder")
    need(DATA)
    import alignment
    import dataset
    import image_jepa
    import mapping
    import text_jepa

    rng = np.random.default_rng(body.seed)
    text = text_jepa.embed_all(text_model)  # (N_CONFIGS, DIM)
    image = image_jepa.embed_all(image_model, dataset.load(str(DATA)))  # (N_CONFIGS, DIM)
    anchors = alignment.base_anchors(body.anchors, rng)  # configurations whose pair Léa gives
    pairs = np.stack([anchors, anchors], axis=1)  # (m, 2), image index and text index
    # image i <-> text perm[i]; whitened because match assumes a pure rotation
    perm = alignment.match(alignment.whiten(image), alignment.whiten(text), pairs, rng)
    to_image = mapping.fit(text[perm], image, body.seed)  # on the found pairs
    torch.save(to_image.state_dict(), CHECKPOINTS / "mapping.pt")
    accuracy = float(np.mean(perm == np.arange(configurations.N_CONFIGS)))
    return {"anchors": [int(a) for a in anchors], "accuracy": accuracy}


@app.get("/audit")
def audit() -> dict:
    """Factor values that an alignment without pairs can confuse."""
    text_model = load("text_jepa", "Encoder")
    import alignment
    import text_jepa

    return {"confusions": alignment.audit(text_jepa.embed_all(text_model))}


@app.post("/generate")
def generate(sheet: Sheet) -> dict[str, list[int]]:
    try:
        index = configurations.encode(sheet.config)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    text_model = load("text_jepa", "Encoder")
    unet = load("diffusion", "UNet")
    judge = load("classifier", "Classifier")
    need(CHECKPOINTS / "mapping.pt")  # written by /align
    import classifier
    import dataset
    import diffusion
    import mapping
    import text_jepa

    to_image = mapping.Map(text_jepa.DIM)
    to_image.load_state_dict(torch.load(CHECKPOINTS / "mapping.pt", map_location="cpu"))
    embedding = torch.tensor(text_jepa.embed_all(text_model)[index], dtype=torch.float32)
    with torch.no_grad():
        condition = to_image(embedding[None]).to(DEVICE).repeat(sheet.n, 1)  # (n, DIM)
    images = diffusion.sample(unet, condition, GUIDANCE)  # (n, 3, 64, 64) in [-1, 1]
    checked = classifier.check(judge, images, torch.tensor(sheet.config, device=DEVICE))  # (n,)
    versions = {
        file: hashlib.sha256((CHECKPOINTS / file).read_bytes()).hexdigest()[:12]
        for file in ("text_jepa.pt", "mapping.pt", "diffusion.pt", "classifier.pt")
    }
    ids = []
    for pixels, ok in zip(dataset.denormalize(images.cpu().numpy()), checked, strict=True):
        ids.append(storage.record(DB, IMAGES, pixels, sheet.config, versions, bool(ok)))
    return {"ids": ids}


@app.get("/generate")
def history() -> list[dict]:
    return storage.history(DB)


@app.get("/generate/{id}")
def image(id: int) -> FileResponse:
    paths = {row["id"]: row["path"] for row in storage.history(DB)}
    if id not in paths:
        raise HTTPException(404, f"generation {id} does not exist")
    return FileResponse(paths[id], media_type="image/png")


@app.get("/review")
def queue() -> list[dict]:
    return storage.pending(DB)


@app.post("/review")
def review(decision: Decision) -> dict[str, int]:
    try:
        storage.review(DB, decision.id, decision.accepted, decision.reviewer)
    except ValueError as e:
        raise HTTPException(404, str(e)) from e
    return {"id": decision.id}
