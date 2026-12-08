"""运行 A2 消融实验：4 头仅通道注意力 CA（MS-Celeb，CE + AffinityLoss）。"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ablation.A2_ca_only.model import build_model
from ablation.common import parse_train_args, run_experiment


def main(argv: list[str] | None = None):
    args = parse_train_args("A2: 4 头仅通道注意力 CA（MS-Celeb，CE + AffinityLoss）", argv)
    return run_experiment(
        name="A2_ca_only",
        group="A",
        title="+ 仅通道注意力 (CA)",
        attention_mode="ca",
        num_head=4,
        model=build_model(),
        use_affinity_loss=True,
        use_partition_loss=False,
        args=args,
    )


if __name__ == "__main__":
    main()
