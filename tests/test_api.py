import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageOps

from moderation.api import app
from moderation.cascade import Moderator

client = TestClient(app)
FIELDS = {"label", "score", "step", "reason", "needs_review", "script"}
CLASSES = ["acceptable", "hateful", "scam", "spam"]


class FixedModel:
    """Stand-in model returning fixed probabilities, to test the cascade logic alone."""
    classes_ = CLASSES

    def __init__(self, proba):
        self.proba = proba

    def predict_proba(self, texts):
        return np.array([self.proba])


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_response_contract():
    r = client.post("/moderate/text", json={"text": "Nouvelle boulangerie ouverte à côté de la poste"})
    assert r.status_code == 200
    body = r.json()
    assert set(body) == FIELDS
    assert body["label"] in CLASSES
    assert 0.0 <= body["score"] <= 1.0
    assert body["step"] in {"rules", "model", "human_review"}
    assert isinstance(body["needs_review"], bool)


def test_rule_decides_obvious_scam():
    body = client.post("/moderate/text", json={"text": "mabrouk rba7t iphone, ab3ath 20 dt 3la 99 000 111"}).json()
    assert (body["label"], body["step"], body["needs_review"], body["script"]) == ("scam", "rules", False, "arabizi")


@pytest.mark.parametrize("payload", [{"text": ""}, {"text": "x" * 2001}, {}])
def test_invalid_input_is_rejected(payload):
    assert client.post("/moderate/text", json=payload).status_code == 422


def test_low_confidence_goes_to_human():
    d = Moderator(FixedModel([0.4, 0.3, 0.2, 0.1]), review_threshold=0.5).moderate("texte neutre")
    assert d.step == "human_review" and d.needs_review and d.label == "acceptable"


def test_blocking_needs_more_confidence_than_accepting():
    m = Moderator(FixedModel([0.1, 0.6, 0.2, 0.1]), review_threshold=0.5, block_threshold=0.7)
    assert m.moderate("x").needs_review          # 0.6 "hateful" < 0.7: a human decides
    m = Moderator(FixedModel([0.6, 0.2, 0.1, 0.1]), review_threshold=0.5, block_threshold=0.7)
    assert not m.moderate("x").needs_review      # 0.6 "acceptable" >= 0.5: published


def _png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def test_image_reuse_detected_including_mirror():
    img = Image.new("RGB", (400, 300), (40, 90, 160))
    d = ImageDraw.Draw(img)
    d.ellipse([50, 50, 200, 200], fill=(240, 200, 30))
    d.rectangle([250, 180, 380, 280], fill=(200, 30, 60))
    first = client.post("/images/duplicates", files={"file": ("a.png", _png(img), "image/png")}).json()
    assert first["is_reused"] is False
    again = client.post("/images/duplicates", files={"file": ("b.png", _png(ImageOps.mirror(img)), "image/png")}).json()
    assert again["is_reused"] is True and again["matches"][0]["id"] == "a.png"


def test_non_image_is_rejected():
    r = client.post("/images/duplicates", files={"file": ("x.png", b"not an image", "image/png")})
    assert r.status_code == 422
