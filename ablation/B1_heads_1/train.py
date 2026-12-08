"""运行 B1 消融实验：单头 DAN（K=1，MS-Celeb，CE + AffinityLoss）。"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ablation.B1_heads_1.model import build_model
from ablation.common import parse_train_args, run_experiment


def main(argv: list[str] | None = None):
    args = parse_train_args("B1: 单头 DAN（K=1，MS-Celeb，CE + AffinityLoss）", argv)
    return run_experiment(
        name="B1_heads_1",
        group="B",
        title="DAN (K=1 单头)",
        attention_mode="sa_ca",
        num_head=1,
        model=build_model(),
        use_affinity_loss=True,
        use_partition_loss=False,
        args=args,
    )


if __name__ == "__main__":
    main()
