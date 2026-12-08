"""绘制 DAN 或 ResNet18 的 Grad-CAM 原图、热力图和叠加图。"""

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from matplotlib.figure import Figure
from PIL import Image, ImageOps
import torch
from torch.nn import functional as F

from evaluation.raf_inference import (
    add_inference_arguments,
    classification_logits,
    load_expression_model,
    select_device,
)
from training.train_resnet18 import LABELS


@torch.enable_grad()
def compute_grad_cam(model, batch, target_layer, target, output_size):
    """用目标类别的 logit 和目标层的特征图计算单张图片的 Grad-CAM。"""
    activation = None

    def capture(_module, _inputs, output):
        nonlocal activation
        if not isinstance(output, torch.Tensor) or output.ndim != 4:
            raise ValueError("The target layer must return a spatial tensor of shape [N, C, H, W].")
        activation = output
        # 下游 ResNet 层可能原地修改张量，保留钩子捕获时的特征图。
        return output.clone()

    with target_layer.register_forward_hook(capture):
        logits = classification_logits(model, batch.detach().requires_grad_(True))[0]
    if activation is None:
        raise ValueError("The target layer did not run during model inference.")

    if target is None:
        target = logits.argmax().item()
    gradient, = torch.autograd.grad(logits[target], activation)
    with torch.no_grad():
        # 对梯度做空间平均，用得到的通道权重加权特征图，再取正贡献。
        weights = gradient.mean(dim=(-2, -1), keepdim=True)
        heatmap = (weights * activation).sum(dim=1, keepdim=True).relu()
        heatmap = F.interpolate(heatmap, size=output_size, mode="bilinear", align_corners=False)[0, 0]
        peak = heatmap.amax()
        heatmap = heatmap / torch.where(peak > 0, peak, 1.0)
        probabilities = logits.softmax(dim=0)
    return heatmap.cpu().numpy(), target, probabilities.cpu()


def save_grad_cam(image, heatmap, model_name, target, probabilities, output: Path) -> None:
    predicted = probabilities.argmax().item()
    figure = Figure(figsize=(9.3, 3.8), layout="constrained")
    original, activation, overlay = figure.subplots(1, 3)
    original.imshow(image)
    activation.imshow(heatmap, cmap="inferno", vmin=0, vmax=1)
    overlay.imshow(image)
    overlay.imshow(heatmap, cmap="inferno", vmin=0, vmax=1, alpha=0.65 * heatmap)
    for ax, title in zip((original, activation, overlay), ("Input image", "Grad-CAM", "Overlay")):
        ax.set_title(title)
        ax.set_axis_off()
    prediction = f"Prediction {LABELS[predicted]} ({probabilities[predicted]:.1%})"
    explanation = prediction
    if target != predicted:
        explanation = f"Target {LABELS[target]} ({probabilities[target]:.1%})  ·  {prediction}"
    figure.suptitle(f"{model_name} | {explanation}")

    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=300)
    print(f"{model_name} | {explanation}")
    print(f"Saved {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_inference_arguments(parser)
    parser.add_argument("--image", type=Path, required=True, help="Path to a cropped face image.")
    parser.add_argument("--target-class", choices=LABELS, help="Class to explain. Defaults to the prediction.")
    parser.add_argument("--target-layer", default="features.7.1", help="Module path for a spatial feature layer.")
    parser.add_argument("--output", type=Path, help="Image output path. Default: cam_result/<image>_<model>_gradcam.png.")
    args = parser.parse_args()

    try:
        device = select_device(args.device)
        model, name, transform = load_expression_model(
            args.checkpoint, device, legacy_resnet_normalization=args.legacy_resnet_normalization,
        )
        with Image.open(args.image) as file:
            image = ImageOps.exif_transpose(file).convert("RGB")
        batch = transform(image).unsqueeze(0).to(device)
        layer = model.get_submodule(args.target_layer)
        target = LABELS.index(args.target_class) if args.target_class else None
        heatmap, target, probabilities = compute_grad_cam(model, batch, layer, target, (image.height, image.width))
        output = args.output or Path("cam_result") / f"{args.image.stem}_{name.lower()}_gradcam.png"
        save_grad_cam(image, heatmap, name, target, probabilities, output)
    except (AttributeError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
