"""运行 A1 消融实验：4 头仅空间注意力 SA（MS-Celeb，CE + AffinityLoss）。"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ablation.A1_sa_only.model import build_model
from ablation.common import parse_train_args, run_experiment


def main(argv: list[str] | None = None):
    args = parse_train_args("A1: 4 头仅空间注意力 SA（MS-Celeb，CE + AffinityLoss）", argv)
    return run_experiment(
        name="A1_sa_only",
        group="A",
        title="+ 仅空间注意力 (SA)",
        attention_mode="sa",
        num_head=4,
        model=build_model(),
        use_affinity_loss=True,
        use_partition_loss=False,
        args=args,
    )


if __name__ == "__main__":
    main()
