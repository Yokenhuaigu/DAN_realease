"""运行 A4 完整模型实验：4 头完整 DAN（MS-Celeb，CE + AffinityLoss + PartitionLoss）。"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ablation.A4_dan_full.model import build_model
from ablation.common import parse_train_args, run_experiment


def main(argv: list[str] | None = None):
    args = parse_train_args("A4: 4 头完整 DAN（MS-Celeb，CE + AffinityLoss + PartitionLoss）", argv)
    return run_experiment(
        name="A4_dan_full",
        group="A",
        title="完整 DAN (4头 + PT)",
        attention_mode="sa_ca",
        num_head=4,
        model=build_model(),
        use_affinity_loss=True,
        use_partition_loss=True,
        args=args,
    )


if __name__ == "__main__":
    main()
