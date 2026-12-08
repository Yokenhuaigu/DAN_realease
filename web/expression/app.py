"""Serve the standalone expression classifier on a local port."""

import argparse
import base64
from io import BytesIO
from pathlib import Path
import sys

if __package__ in (None, ""):
    PROJECT_ROOT = Path(__file__).resolve().parents[2]
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

from flask import Flask, jsonify, render_template, request
from PIL import Image, ImageOps, UnidentifiedImageError
from werkzeug.exceptions import RequestEntityTooLarge

from utils.demo_assets import ensure_demo_weights
from utils.gpu_runtime import require_cuda
from web.expression.classifier import CHECKPOINT, ExpressionClassifier, ModelUnavailable


MAX_UPLOAD_BYTES = 12 * 1024 * 1024
MAX_IMAGE_PIXELS = 24_000_000
MAX_PREVIEW_SIDE = 1280
IMAGE_FORMATS = ("JPEG", "PNG", "WEBP")


class InvalidPhoto(Exception):
    """The uploaded payload cannot be used as a still image."""


def decode_photo(payload):
    try:
        with Image.open(BytesIO(payload), formats=IMAGE_FORMATS) as source:
            if source.width * source.height > MAX_IMAGE_PIXELS:
                raise InvalidPhoto("照片的像素尺寸太大，请缩小后重新选择。")
            if getattr(source, "n_frames", 1) != 1:
                raise InvalidPhoto("请选择一张静态的 JPG、PNG 或 WebP 照片。")
            oriented = ImageOps.exif_transpose(source)
            oriented.thumbnail((MAX_PREVIEW_SIDE, MAX_PREVIEW_SIDE), Image.Resampling.LANCZOS)
            if "A" in oriented.getbands() or "transparency" in oriented.info:
                foreground = oriented.convert("RGBA")
                background = Image.new("RGB", foreground.size, "white")
                background.paste(foreground, mask=foreground.getchannel("A"))
                return background
            return oriented.convert("RGB")
    except Image.DecompressionBombError as error:
        raise InvalidPhoto("照片的像素尺寸太大，请缩小后重新选择。") from error
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as error:
        raise InvalidPhoto("无法读取这张照片，请选择有效的 JPG、PNG 或 WebP 文件。") from error


def create_app(classifier=None):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES + 64 * 1024
    recognizer = classifier if classifier is not None else ExpressionClassifier()

    @app.get("/")
    def index():
        return render_template("index.html", checkpoint_name=CHECKPOINT.name)

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_error):
        return jsonify(error="照片超过 12 MB，请压缩后重新选择。"), 413

    @app.errorhandler(InvalidPhoto)
    def invalid_photo(error):
        return jsonify(error=str(error)), 400

    @app.errorhandler(ModelUnavailable)
    def missing_model(error):
        app.logger.error("DAN checkpoint load failed", exc_info=error)
        return jsonify(error=str(error)), 503

    @app.post("/api/predict")
    def predict():
        uploads = request.files.getlist("photo")
        if len(uploads) != 1 or not uploads[0].filename:
            raise InvalidPhoto("请选择一张照片。")
        payload = uploads[0].stream.read(MAX_UPLOAD_BYTES + 1)
        if len(payload) > MAX_UPLOAD_BYTES:
            raise RequestEntityTooLarge()
        image = decode_photo(payload)
        faces, detected_count = recognizer.predict(image)
        output = BytesIO()
        image.save(output, format="JPEG", quality=90)
        encoded = base64.b64encode(output.getvalue()).decode("ascii")
        response = jsonify(
            image={"width": image.width, "height": image.height, "src": f"data:image/jpeg;base64,{encoded}"},
            faces=faces, detected_count=detected_count,
        )
        response.headers["Cache-Control"] = "no-store"
        return response

    return app


def main():
    parser = argparse.ArgumentParser(description="单独启动 DAN 照片识别")
    parser.add_argument("--port", type=int, default=17863)
    parser.add_argument("--device", choices=("cuda", "cuda:0"), default="cuda")
    args = parser.parse_args()
    try:
        device = require_cuda()
        ensure_demo_weights((CHECKPOINT,))
    except RuntimeError as error:
        parser.exit(1, f"启动失败：{error}\n")
    app = create_app(ExpressionClassifier(CHECKPOINT, device))
    app.run(host="127.0.0.1", port=args.port, use_reloader=False)


if __name__ == "__main__":
    main()
