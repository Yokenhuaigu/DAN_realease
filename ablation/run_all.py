"""按组批量运行消融实验，每组跑完自动刷新汇总表与全部曲线图。"""

import argparse
import importlib
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ablation.common import DEFAULT_OUTPUT_DIR
from ablation.summarize import summarize_ablation_dir
from training.train_resnet18 import RAF_PATH


GROUPS = {
    "A": (
        "A0_baseline_resnet18",
        "A1_sa_only",
        "A2_ca_only",
        "A3_sa_ca",
        "A4_dan_full",
    ),
    "B": (
        "B1_heads_1",
        "B2_heads_2",
        "A4_dan_full",
        "B3_heads_8",
    ),
    "all": (
        "A0_baseline_resnet18",
        "A1_sa_only",
        "A2_ca_only",
        "A3_sa_ca",
        "A4_dan_full",
        "B1_heads_1",
        "B2_heads_2",
        "B3_heads_8",
    ),
}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="批量运行 Group A / Group B 消融实验并生成汇总报告")
    parser.add_argument("--group", default="all", choices=("A", "B", "all"), help="选择运行分组")
    parser.add_argument("--raf-path", type=Path, default=RAF_PATH, help="RAF-DB 数据集根目录")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="输出根目录")
    parser.add_argument("--epochs", type=int, default=40, help="每个实验训练轮数")
    parser.add_argument("--batch-size", type=int, default=32, help="批大小")
    parser.add_argument("--workers", type=int, default=0, help="DataLoader 子进程数")
    parser.add_argument("--lr", type=float, default=0.0125, help="初始学习率（每 10 轮 ×0.1 阶梯下降）")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--force", action="store_true", help="重跑已存在 metrics.json 的实验")
    args = parser.parse_args(argv)

    forward_args = [
        "--raf-path", str(args.raf_path),
        "--output-dir", str(args.output_dir),
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
        "--workers", str(args.workers),
        "--lr", str(args.lr),
        "--seed", str(args.seed),
    ]

    for exp_name in GROUPS[args.group]:
        metrics_file = Path(args.output_dir).resolve() / exp_name / "metrics.json"
        if metrics_file.is_file() and not args.force:
            print(f"[Skip] {exp_name} 已完成：{metrics_file}")
            continue
        module = importlib.import_module(f"ablation.{exp_name}.train")
        module.main(forward_args)
        summarize_ablation_dir(args.output_dir)

    summarize_ablation_dir(args.output_dir)


if __name__ == "__main__":
    main()
