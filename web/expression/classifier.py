"""Detect frontal faces and classify each crop with the trained DAN model."""

from pathlib import Path
from threading import Lock

import cv2
import numpy as np
import torch
from torchvision import transforms

from networks.dan import DAN
from utils.demo_assets import DAN_EXPRESSION


# The highest recorded validation accuracy among the saved RAF-DB runs.
CHECKPOINT = DAN_EXPRESSION
EXPRESSIONS = (
    ("surprise", "惊讶"), ("fear", "恐惧"), ("disgust", "厌恶"), ("happiness", "高兴"),
    ("sadness", "悲伤"), ("anger", "愤怒"), ("neutral", "中性"),
)
RGB_MEAN = (0.485, 0.456, 0.406)
RGB_STD = (0.229, 0.224, 0.225)
MAX_FACES = 12


class ModelUnavailable(Exception):
    """The saved checkpoint cannot be loaded for inference."""


class ExpressionClassifier:
    def __init__(self, checkpoint=CHECKPOINT, device="cuda:0"):
        self.checkpoint = Path(checkpoint)
        self.device = torch.device(device)
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(RGB_MEAN, RGB_STD),
        ])
        self._detector = cv2.CascadeClassifier()
        cascade = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        # FileStorage accepts XML text and also works when the installation path contains Chinese characters.
        self._cascade_data = cv2.FileStorage(cascade.read_text(encoding="utf-8"), cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
        if not self._detector.read(self._cascade_data.getFirstTopLevelNode()):
            raise RuntimeError("无法加载 OpenCV 人脸检测模型。")
        self._model = None
        self._lock = Lock()

    def _load_model(self):
        try:
            state = torch.load(self.checkpoint, map_location="cpu", weights_only=True)["model_state_dict"]
            head_ids = {name.split(".", 1)[0] for name in state if name.startswith("cat_head")}
            if head_ids != {f"cat_head{index}" for index in range(4)}:
                raise ValueError("Expected four attention heads")
            model = DAN(num_class=len(EXPRESSIONS), num_head=len(head_ids), pretrained=False)
            model.load_state_dict(state, strict=True)
            return model.to(self.device).eval()
        except (OSError, KeyError, RuntimeError, ValueError) as error:
            raise ModelUnavailable("无法加载 DAN 分类权重，请检查本地模型文件。") from error

    def detect(self, image):
        width, height = image.size
        if min(width, height) < 36:
            return []
        with self._lock:
            grayscale = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
            detections = self._detector.detectMultiScale(
                cv2.equalizeHist(grayscale), scaleFactor=1.1, minNeighbors=5, minSize=(36, 36),
            )
        boxes = []
        for left, top, box_width, box_height in detections:
            x, y = max(0, int(left)), max(0, int(top))
            right = min(width, int(left + box_width))
            bottom = min(height, int(top + box_height))
            if right > x and bottom > y:
                boxes.append({"x": x, "y": y, "width": right - x, "height": bottom - y})
        return sorted(boxes, key=lambda box: (-box["width"] * box["height"], box["y"], box["x"]))

    @torch.inference_mode()
    def predict(self, image):
        detected = self.detect(image)
        if not detected:
            return [], 0

        boxes = detected[:MAX_FACES]
        crops = []
        for box in boxes:
            x, y, width, height = (box[key] for key in ("x", "y", "width", "height"))
            margin = round(0.08 * max(width, height))
            crop = image.crop((
                max(0, x - margin), max(0, y - margin),
                min(image.width, x + width + margin), min(image.height, y + height + margin),
            ))
            crops.append(self.transform(crop))
        batch = torch.stack(crops).to(self.device)

        with self._lock:
            if self._model is None:
                self._model = self._load_model()
            model = self._model
        logits, _, _ = model(batch)
        probabilities = logits.softmax(dim=1).cpu().tolist()
        faces = [
            {"box": box, "scores": [
                {"label": label, "name": name, "probability": value}
                for (label, name), value in zip(EXPRESSIONS, scores, strict=True)
            ]}
            for box, scores in zip(boxes, probabilities, strict=True)
        ]
        return faces, len(detected)
