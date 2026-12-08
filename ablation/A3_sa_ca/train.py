"""运行 A3 消融实验：4 头完整交叉注意力 SA+CA（MS-Celeb，CE + AffinityLoss）。"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ablation.A3_sa_ca.model import build_model
from ablation.common import parse_train_args, run_experiment


def main(argv: list[str] | None = None):
    args = parse_train_args("A3: 4 头完整交叉注意力 SA+CA（MS-Celeb，CE + AffinityLoss）", argv)
    return run_experiment(
        name="A3_sa_ca",
        group="A",
        title="+ 完整交叉注意力 (SA+CA)",
        attention_mode="sa_ca",
        num_head=4,
        model=build_model(),
        use_affinity_loss=True,
        use_partition_loss=False,
        args=args,
    )


if __name__ == "__main__":
    main()
