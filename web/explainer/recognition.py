"""Load a trained expression model and trace inference on the fixed face crop."""

import base64
from io import BytesIO
from pathlib import Path
from threading import Lock

from networks.resnet18 import ResNet18
from training.train_resnet18 import LABELS, RGB_MEAN, RGB_STD
import torch
from torchvision import transforms


CHECKPOINTS = Path(__file__).resolve().parents[2] / "checkpoints"


def score_rows(scores):
    return [{"label": label, "value": value} for label, value in zip(LABELS, scores, strict=True)]


class ModelUnavailable(Exception):
    pass


class ExpressionRecognizer:
    def __init__(self, checkpoint, device, *, architecture="resnet18"):
        if architecture not in {"resnet18", "dan"}:
            raise ValueError(f"Unknown expression model: {architecture}")
        self.architecture = architecture
        self.device = torch.device(device)
        self.baseline_checkpoint = Path(checkpoint)
        self.baseline = None
        self.checkpoint_epoch = None
        self.lock = Lock()
        self.resize = transforms.Resize((224, 224))
        self.to_tensor = transforms.ToTensor()
        self.normalize = transforms.Normalize(RGB_MEAN, RGB_STD)
        self.baseline_transform = transforms.Compose([self.to_tensor, self.normalize])

    def _load_baseline(self):
        if not self.baseline_checkpoint.is_file():
            name = "DAN" if self.architecture == "dan" else "ResNet18"
            raise ModelUnavailable(f"未找到固定演示的 {name} 七分类权重。")
        state = torch.load(self.baseline_checkpoint, map_location="cpu", weights_only=True)
        params = state["model_state_dict"]
        if self.architecture == "dan":
            from networks.dan import DAN

            heads = {key.split(".", 1)[0] for key in params if key.startswith("cat_head")}
            if not heads or heads != {f"cat_head{i}" for i in range(len(heads))}:
                raise ModelUnavailable("DAN 权重里的注意力头编号不完整。")
            classifier = params.get("fc.weight")
            if classifier is None or tuple(classifier.shape) != (len(LABELS), 512):
                raise ModelUnavailable("DAN 演示需要输入 512 维、输出七类的分类层权重。")
            model = DAN(num_class=len(LABELS), num_head=len(heads), pretrained=False)
        else:
            model = ResNet18(num_class=len(LABELS), pretrained=False)
        model.load_state_dict(params, strict=True)
        self.checkpoint_epoch = state.get("iter")
        self.baseline = model.to(self.device).eval()

    @torch.inference_mode()
    def explore(self, photo):
        from .explainer import make_trace

        if self.architecture == "dan":
            from .dan_explainer import make_dan_trace

            trace_photo = make_dan_trace
        else:
            trace_photo = make_trace
        with self.lock:
            if self.baseline is None:
                self._load_baseline()

            resized = self.resize(photo)
            rgb = self.to_tensor(resized)
            batch = self.normalize(rgb).unsqueeze(0).to(self.device)
            trace = trace_photo(self.baseline, batch, rgb, self.baseline_checkpoint.name,
                                mean=self.normalize.mean, std=self.normalize.std)

        buffer = BytesIO()
        resized.save(buffer, format="PNG")
        return trace, base64.b64encode(buffer.getvalue()).decode("ascii")
