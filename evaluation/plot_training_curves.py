"""从 DAN 或 ResNet18 的逐轮训练日志绘制 Loss 和 Accuracy。"""

import argparse
from pathlib import Path
import re

from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter


EPOCH = re.compile(r"^\s*\[Epoch\s+(\d+)\]\s*")
NUMBER = r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?"
METRICS = re.compile(
    rf"\b(?P<phase>Training|Validation) accuracy\s*:?\s*(?P<accuracy>{NUMBER})[.,]\s*"
    rf"(?:(?:bacc|balanced accuracy)\s*:?\s*{NUMBER}[.,]\s*)?"
    rf"loss\s*:?\s*(?P<loss>{NUMBER})(?=[.,\s]|$)",
    re.IGNORECASE,
)


def read_epoch_metrics(path: Path) -> dict[str, dict[int, tuple[float, float]]]:
    """按 Training / Validation 返回每轮的 (accuracy, loss)。"""
    content = path.read_bytes()
    encoding = "utf-16" if content.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
    metrics = {"Training": {}, "Validation": {}}

    for line_number, line in enumerate(content.decode(encoding).splitlines(), start=1):
        epoch_match = EPOCH.match(line)
        if epoch_match is None:
            continue

        epoch = int(epoch_match[1])
        for match in METRICS.finditer(line, epoch_match.end()):
            phase = match["phase"].capitalize()
            values = (float(match["accuracy"]), float(match["loss"]))
            if epoch in metrics[phase] and metrics[phase][epoch] != values:
                raise ValueError(f"{path}, line {line_number}: conflicting {phase} data for epoch {epoch}")
            metrics[phase][epoch] = values

    if not any(metrics.values()):
        raise ValueError(f"No per-epoch training metrics found in {path}")
    return metrics


def save_training_curves(metrics, output_dir: Path, evaluation_label: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, index in (("loss", 1), ("accuracy", 0)):
        figure = Figure(figsize=(7.4, 4.4), layout="constrained")
        ax = figure.subplots()
        for phase, label, color, marker in (
            ("Training", "Training", "#146b72", "o"),
            ("Validation", evaluation_label, "#b4532d", "s"),
        ):
            records = sorted(metrics[phase].items())
            if records:
                ax.plot(
                    [epoch for epoch, _ in records], [values[index] for _, values in records],
                    label=label, color=color, marker=marker, markersize=3, linewidth=1.7,
                )
        ax.set(title=f"{name.capitalize()} by epoch", xlabel="Epoch", ylabel=name.capitalize())
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if name == "accuracy":
            ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False)
        output = output_dir / f"{name}.png"
        figure.savefig(output, dpi=300)
        print(f"Saved {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, required=True, help="Path to one training.log file.")
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/visualizations/curves"))
    parser.add_argument("--eval-label", default="Validation", help="Legend label for the evaluation curve.")
    args = parser.parse_args()

    try:
        metrics = read_epoch_metrics(args.log)
        save_training_curves(metrics, args.output_dir, args.eval_label)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
