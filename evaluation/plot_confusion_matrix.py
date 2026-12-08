"""在 RAF-DB 官方测试集上推理并绘制七类表情混淆矩阵。"""

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
import numpy as np
from sklearn.metrics import confusion_matrix
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from evaluation.raf_inference import (
    add_inference_arguments,
    classification_logits,
    load_expression_model,
    select_device,
)
from training.train_resnet18 import LABELS, RAF_PATH, RafDataSet


@torch.inference_mode()
def evaluate_confusion_matrix(model, loader, device):
    targets = []
    predictions = []
    for images, labels in tqdm(loader, desc="RAF-DB test", unit="batch"):
        logits = classification_logits(model, images.to(device))
        targets.append(labels.numpy())
        predictions.append(logits.argmax(dim=1).cpu().numpy())

    return confusion_matrix(np.concatenate(targets), np.concatenate(predictions), labels=range(len(LABELS)))


def save_confusion_matrix(matrix, model_name: str, output: Path) -> None:
    support = matrix.sum(axis=1)
    fractions = np.divide(matrix, support[:, None], out=np.zeros_like(matrix, dtype=float), where=support[:, None] > 0)
    accuracy = matrix.trace() / matrix.sum()
    balanced_accuracy = fractions.diagonal()[support > 0].mean()

    figure = Figure(figsize=(8.0, 6.6), layout="constrained")
    ax = figure.subplots()
    image = ax.imshow(fractions, cmap="Blues", vmin=0, vmax=1)
    figure.colorbar(image, ax=ax, fraction=0.05, format=PercentFormatter(1.0), label="Share of true class")
    ax.set(
        title=f"{model_name} | RAF-DB test set\nAccuracy {accuracy:.2%}  ·  Balanced accuracy {balanced_accuracy:.2%}",
        xlabel="Predicted label", ylabel="True label",
        xticks=range(len(LABELS)), yticks=range(len(LABELS)), xticklabels=LABELS, yticklabels=LABELS,
    )
    ax.tick_params(axis="x", labelrotation=35)
    for row, col in np.ndindex(matrix.shape):
        fraction = fractions[row, col]
        percentage = f"{fraction:.1%}" if support[row] else "—"
        ax.text(col, row, f"{matrix[row, col]:,}\n{percentage}", ha="center", va="center",
                fontsize=9, color="white" if fraction >= 0.55 else "#162534")

    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=300)
    print(f"{model_name}: {matrix.sum():,} test images, accuracy {accuracy:.2%}, balanced accuracy {balanced_accuracy:.2%}")
    print(f"Saved {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_inference_arguments(parser)
    parser.add_argument("--raf-path", type=Path, default=RAF_PATH, help="RAF-DB root containing EmoLabel and Image.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("checkpoints/visualizations/confusion_matrix.png"))
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 0:
        parser.error("--batch-size must be positive and --workers must be nonnegative.")

    try:
        device = select_device(args.device)
        model, name, transform = load_expression_model(
            args.checkpoint, device, legacy_resnet_normalization=args.legacy_resnet_normalization,
        )
        dataset = RafDataSet(args.raf_path, phase="test", transform=transform)
        loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.workers, shuffle=False)
        matrix = evaluate_confusion_matrix(model, loader, device)
        save_confusion_matrix(matrix, name, args.output)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
