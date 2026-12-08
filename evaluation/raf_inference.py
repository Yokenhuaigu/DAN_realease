"""混淆矩阵和 Grad-CAM 共用的 RAF-DB 模型加载与预处理。"""

from pathlib import Path

import torch

from networks.dan import DAN
from networks.resnet18 import ResNet18
from training.train_resnet18 import LABELS, RGB_MEAN, RGB_STD, evaluation_transform
from utils.gpu_runtime import CudaUnavailable, require_cuda


def add_inference_arguments(parser) -> None:
    parser.add_argument("--checkpoint", type=Path, required=True, help="Trained seven-class checkpoint (.pth).")
    parser.add_argument("--device", choices=("cuda", "cuda:0"), default="cuda")
    parser.add_argument(
        "--legacy-resnet-normalization", action="store_true",
        help="Reproduce historical ResNet18 evaluation with the ImageNet mean and std swapped.",
    )


def select_device(requested: str) -> torch.device:
    if requested not in ("cuda", "cuda:0"):
        raise ValueError("此入口使用 cuda:0。")
    try:
        return require_cuda()
    except CudaUnavailable as error:
        raise SystemExit(str(error)) from error


def load_expression_model(path: Path, device: torch.device, *, legacy_resnet_normalization=False):
    state = torch.load(path, map_location="cpu", weights_only=True)
    params = state.get("model_state_dict")
    if params is None or "fc.weight" not in params or params["fc.weight"].shape != (len(LABELS), 512):
        raise ValueError("Use a trained RAF-DB seven-class checkpoint from checkpoints/, such as best.pth.")
    if tuple(state.get("labels", LABELS)) != LABELS:
        raise ValueError("Checkpoint class order does not match RAF-DB.")

    heads = {key.split(".", 1)[0] for key in params if key.startswith("cat_head")}
    if heads:
        if heads != {f"cat_head{i}" for i in range(len(heads))}:
            raise ValueError("DAN checkpoint has incomplete attention head numbering.")
        if legacy_resnet_normalization:
            raise ValueError("--legacy-resnet-normalization applies to ResNet18 checkpoints only.")
        model = DAN(num_class=len(LABELS), num_head=len(heads), pretrained=False)
        name = "DAN"
    else:
        model = ResNet18(num_class=len(LABELS), pretrained=False)
        name = "ResNet18"
    model.load_state_dict(params, strict=True)

    normalization = state.get("normalization", {"mean": RGB_MEAN, "std": RGB_STD})
    if legacy_resnet_normalization:
        normalization = {"mean": RGB_STD, "std": RGB_MEAN}
    return model.to(device).eval(), name, evaluation_transform(**normalization)


def classification_logits(model, inputs):
    output = model(inputs)
    # DAN 返回 (logits, backbone_features, heads)，ResNet18 直接返回 logits。
    return output[0] if isinstance(output, tuple) else output
