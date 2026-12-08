"""运行 B3 消融实验：八头 DAN（K=8，MS-Celeb，CE + AffinityLoss + PartitionLoss）。"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ablation.B3_heads_8.model import build_model
from ablation.common import parse_train_args, run_experiment


def main(argv: list[str] | None = None):
    args = parse_train_args("B3: 八头 DAN（K=8，MS-Celeb，CE + AffinityLoss + PartitionLoss）", argv)
    return run_experiment(
        name="B3_heads_8",
        group="B",
        title="DAN (K=8 八头)",
        attention_mode="sa_ca",
        num_head=8,
        model=build_model(),
        use_affinity_loss=True,
        use_partition_loss=True,
        args=args,
    )


if __name__ == "__main__":
    main()
