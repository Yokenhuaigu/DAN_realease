"""Exercise uploads, image decoding, and trained local inference."""

import base64
import math
from io import BytesIO
from pathlib import Path

import pytest
import torch
from PIL import Image

from web.expression.app import create_app
from web.expression.classifier import CHECKPOINT, EXPRESSIONS, ExpressionClassifier


PUBLIC_SAMPLE = Path(__file__).resolve().parents[1] / "web" / "explainer" / "assets" / "fixed-face.png"


def upload(client, image, name="photo.png"):
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    buffer.seek(0)
    return client.post("/api/predict", data={"photo": (buffer, name)})


def test_upload_rejects_missing_corrupt_and_multiple_files():
    client = create_app().test_client()
    assert client.post("/api/predict").status_code == 400
    invalid = client.post("/api/predict", data={"photo": (BytesIO(b"not an image"), "photo.png")})
    assert invalid.status_code == 400 and invalid.get_json()["error"]
    multiple = client.post("/api/predict", data={"photo": [
        (BytesIO(b"a"), "first.jpg"), (BytesIO(b"b"), "second.jpg"),
    ]})
    assert multiple.status_code == 400


def test_preview_applies_photo_orientation_before_prediction():
    class Recorder:
        def predict(self, image):
            assert image.mode == "RGB"
            assert image.size == (70, 40)
            return [], 0

    buffer = BytesIO()
    exif = Image.Exif()
    exif[274] = 6
    Image.new("RGB", (40, 70), "white").save(buffer, format="JPEG", exif=exif)
    buffer.seek(0)
    client = create_app(Recorder()).test_client()
    response = client.post("/api/predict", data={"photo": (buffer, "rotated.jpg")})
    assert response.status_code == 200
    payload = response.get_json()
    preview = payload["image"]
    assert (preview["width"], preview["height"]) == (70, 40)
    assert payload["faces"] == [] and payload["detected_count"] == 0
    with Image.open(BytesIO(base64.b64decode(preview["src"].split(",", 1)[1]))) as rendered:
        assert rendered.size == (70, 40)
        assert not rendered.getexif()


@pytest.fixture(scope="module")
def classifier():
    if not CHECKPOINT.is_file():
        pytest.fail(f"Install demo_weights.zip first: {CHECKPOINT}")
    torch.set_num_threads(2)
    return ExpressionClassifier(CHECKPOINT, "cuda:0")


def test_real_photo_detects_a_face_and_returns_seven_checkpoint_probabilities(classifier):
    client = create_app(classifier).test_client()
    with Image.open(PUBLIC_SAMPLE) as image:
        response = upload(client, image)
    assert response.status_code == 200, response.get_json()
    payload = response.get_json()
    assert payload["detected_count"] >= 1
    first = payload["faces"][0]
    x, y, w, h = (first["box"][key] for key in ("x", "y", "width", "height"))
    assert 0 <= x < x + w <= payload["image"]["width"]
    assert 0 <= y < y + h <= payload["image"]["height"]
    assert [(score["label"], score["name"]) for score in first["scores"]] == list(EXPRESSIONS)
    probabilities = [score["probability"] for score in first["scores"]]
    assert all(0 <= probability <= 1 for probability in probabilities)
    assert math.fsum(probabilities) == pytest.approx(1.0, abs=1e-6)
    assert classifier.checkpoint == CHECKPOINT
    assert classifier._model.num_head == 4
    assert next(classifier._model.parameters()).is_cuda


def test_real_detector_handles_no_face_without_guessing(classifier):
    response = upload(create_app(classifier).test_client(), Image.new("RGB", (280, 180), "white"))
    assert response.status_code == 200
    assert response.get_json()["faces"] == []
    assert response.get_json()["detected_count"] == 0
