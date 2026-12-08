"""运行 A0 消融实验：ResNet18 基线（model/resnet18-baseline.pth，仅 CE 损失）。"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ablation.A0_baseline_resnet18.model import build_model
from ablation.common import parse_train_args, run_experiment


def main(argv: list[str] | None = None):
    args = parse_train_args("A0: ResNet18 基线（resnet18-baseline.pth，仅 CE）", argv, default_head_lr_mult=1.0)
    return run_experiment(
        name="A0_baseline_resnet18",
        group="A",
        title="ResNet18 基线",
        attention_mode="none",
        num_head=0,
        model=build_model(),
        use_affinity_loss=False,
        use_partition_loss=False,
        weights_source="resnet18-baseline.pth",
        args=args,
    )


if __name__ == "__main__":
    main()
