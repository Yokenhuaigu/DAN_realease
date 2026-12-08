"""Serve the fixed-image ResNet18 and DAN explainers."""

import argparse
from pathlib import Path
import sys
from threading import Lock

if __package__ in (None, ""):
    PROJECT_ROOT = Path(__file__).resolve().parents[2]
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

from flask import Flask, abort, jsonify, render_template, request, send_file
from jinja2 import ChoiceLoader
from PIL import Image
from werkzeug.exceptions import BadRequest
from werkzeug.middleware.dispatcher import DispatcherMiddleware

from utils.demo_assets import DAN_EXPLAINER, DAN_EXPRESSION, RESNET18_EXPLAINER, ensure_demo_weights
from utils.gpu_runtime import require_cuda
from web.explainer.recognition import ExpressionRecognizer, ModelUnavailable


FIXED_PHOTO = Path(__file__).resolve().parent / "assets" / "fixed-face.png"
# The detector's (69, 49, 91, 91) face box with the recognizer's 8% margin.
FIXED_FACE_BOX = (62, 42, 167, 147)
FIXED_CHECKPOINT = RESNET18_EXPLAINER
DAN_CHECKPOINT = DAN_EXPLAINER


def create_app(recognizer, dan_recognizer=None, *, expression_app=None):
    app = Flask(__name__)
    trace_lock = Lock()
    recognizers = {"resnet18": recognizer, "dan": dan_recognizer}
    samples = {}

    def fixed_sample(model):
        selected = recognizers[model]
        if selected is None:
            abort(404)
        with trace_lock:
            if model not in samples:
                with Image.open(FIXED_PHOTO) as source:
                    face = source.convert("RGB").crop(FIXED_FACE_BOX)
                    trace, preview = selected.explore(face)
                    source_photo = {"crop": list(FIXED_FACE_BOX), "width": source.width, "height": source.height}
                samples[model] = trace, {**trace.overview(), "preview": preview, "source_photo": source_photo}
            return samples[model]

    @app.get("/", defaults={"model": "resnet18"})
    @app.get("/dan", defaults={"model": "dan"}, strict_slashes=False)
    def index(model):
        if recognizers[model] is None:
            abort(404)
        return render_template("index.html", model=model)

    @app.get("/sample-photo")
    def sample_photo():
        return send_file(FIXED_PHOTO)

    @app.errorhandler(BadRequest)
    def invalid_coordinate(error):
        return jsonify(error=error.description), 400

    @app.errorhandler(ModelUnavailable)
    def missing_model(error):
        return jsonify(error=str(error)), 503

    @app.get("/api/explore", defaults={"model": "resnet18"})
    @app.get("/api/dan/explore", defaults={"model": "dan"})
    def explore(model):
        _, overview = fixed_sample(model)
        return jsonify(overview)

    @app.get("/api/explore/<node_id>", defaults={"model": "resnet18"})
    @app.get("/api/dan/explore/<node_id>", defaults={"model": "dan"})
    def explore_node(model, node_id):
        trace, _ = fixed_sample(model)
        if node_id not in trace.nodes:
            return jsonify(error="未找到这个算子。"), 404

        defaults = {"channel": 0, "y": 0, "x": 0, "source_channel": None}
        try:
            positions = {key: int(request.args[key]) if key in request.args else default
                         for key, default in defaults.items()}
        except ValueError as error:
            raise BadRequest("通道和坐标必须为整数。") from error

        maps = request.args.get("maps", "1")
        if maps not in {"0", "1"}:
            raise BadRequest("maps 必须为 0 或 1。")
        try:
            return jsonify(trace.detail(node_id, **positions, include_maps=maps == "1"))
        except (ValueError, IndexError, KeyError) as error:
            raise BadRequest("所选算子、通道或坐标超出有效范围。") from error

    if expression_app is not None:
        links = [("resnet18", "ResNet18", "/")]
        if dan_recognizer is not None:
            links.append(("dan", "DAN", "/dan"))
        links.append(("expression", "表情识别", "/expression/"))
        app.jinja_env.globals["site_links"] = links
        expression_app.jinja_env.globals["site_links"] = links
        expression_app.jinja_loader = ChoiceLoader([expression_app.jinja_loader, app.jinja_loader])
        app.wsgi_app = DispatcherMiddleware(app.wsgi_app, {"/expression": expression_app})

    return app


def main():
    parser = argparse.ArgumentParser(description="启动 ResNet18 和 DAN 网络可视化")
    parser.add_argument("--device", choices=("cuda", "cuda:0"), default="cuda")
    parser.add_argument("--port", type=int, default=17862)
    parser.add_argument("--with-expression", action="store_true", help="启用顶部导航和照片识别")
    args = parser.parse_args()
    try:
        device = require_cuda()
        serve(device, args.port, with_expression=args.with_expression)
    except RuntimeError as error:
        parser.exit(1, f"启动失败：{error}\n")


def serve(device, port, *, with_expression):
    import torch

    checkpoints = (FIXED_CHECKPOINT, DAN_CHECKPOINT)
    if with_expression:
        checkpoints += (DAN_EXPRESSION,)
    ensure_demo_weights(checkpoints)

    # 保持实测特征图与逐像素复算的精度一致。
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    recognizer = ExpressionRecognizer(FIXED_CHECKPOINT, device)
    dan_recognizer = ExpressionRecognizer(DAN_CHECKPOINT, device, architecture="dan")
    expression_app = None
    if with_expression:
        from web.expression.app import create_app as create_expression_app
        from web.expression.classifier import ExpressionClassifier

        expression_app = create_expression_app(ExpressionClassifier(DAN_EXPRESSION, device))
    print(f"请在浏览器打开 http://127.0.0.1:{port}（模型设备 {device}）", flush=True)
    create_app(recognizer, dan_recognizer, expression_app=expression_app).run(
        host="127.0.0.1", port=port, use_reloader=False,
    )


if __name__ == "__main__":
    main()
