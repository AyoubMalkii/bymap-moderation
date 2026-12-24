"""FastAPI service: POST /moderate/text and POST /images/duplicates."""
from __future__ import annotations

import io
import json
import os
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image
from pydantic import BaseModel, Field

from . import model as model_lib
from .cascade import DEFAULT_REVIEW_THRESHOLD, Moderator
from .image_hash import DEFAULT_THRESHOLD, ImageIndex

MODEL_PATH = Path(os.getenv("MODEL_PATH", str(model_lib.DEFAULT_MODEL_PATH)))
_CONFIG = MODEL_PATH.parent / "config.json"
_cfg = json.loads(_CONFIG.read_text()) if _CONFIG.exists() else {}
REVIEW_THRESHOLD = float(os.getenv("REVIEW_THRESHOLD", _cfg.get("review_threshold", DEFAULT_REVIEW_THRESHOLD)))
BLOCK_THRESHOLD = float(os.getenv("BLOCK_THRESHOLD", _cfg.get("block_threshold", REVIEW_THRESHOLD)))
MAX_TEXT_CHARS = 2000
MAX_IMAGE_BYTES = 5 * 1024 * 1024

app = FastAPI(title="ByMap moderation (IA-01 test)", version="1.0.0")
_model = model_lib.load(MODEL_PATH) if MODEL_PATH.exists() else None
moderator = Moderator(_model, review_threshold=REVIEW_THRESHOLD, block_threshold=BLOCK_THRESHOLD)
image_index = ImageIndex(threshold=DEFAULT_THRESHOLD)


class TextIn(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_TEXT_CHARS, examples=["mabrouk rba7t iphone, ab3ath 20 dt 3la 99 000 111"])


class TextOut(BaseModel):
    label: str = Field(..., description="acceptable | hateful | scam | spam")
    score: float = Field(..., description="confidence of the label, 0 to 1 (1.0 when a rule decided)")
    step: str = Field(..., description="rules | model | human_review")
    reason: str
    needs_review: bool
    script: str = Field(..., description="detected script: fr | ar | arabizi")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": _model is not None, "review_threshold": REVIEW_THRESHOLD,
            "block_threshold": BLOCK_THRESHOLD}


@app.post("/moderate/text", response_model=TextOut)
def moderate_text(body: TextIn) -> TextOut:
    if not body.text.strip():
        raise HTTPException(status_code=422, detail="text is empty")
    return TextOut(**moderator.moderate(body.text).to_dict())


@app.post("/images/duplicates")
async def image_duplicates(file: UploadFile = File(...), register: bool = True) -> dict:
    """Check an uploaded image against previously registered images (perceptual hash)."""
    data = await file.read(MAX_IMAGE_BYTES + 1)
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="image larger than 5 MB")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except Exception:
        raise HTTPException(status_code=422, detail="not a readable image")
    matches = image_index.query(img)
    if register:
        image_index.add(file.filename or f"upload-{len(image_index)}", img)
    return {
        "is_reused": bool(matches),
        "threshold": image_index.threshold,
        "matches": [{"id": m.id, "distance": m.distance} for m in matches],
    }
