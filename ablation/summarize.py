"""汇总已完成的消融实验结果，生成 summary.csv、summary.md 以及 Loss/Accuracy/混淆矩阵/对比图。"""

import argparse
import csv
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np

from ablation.common import DEFAULT_OUTPUT_DIR
from training.train_resnet18 import LABELS


EXPERIMENT_ORDER = (
    "A0_baseline_resnet18",
    "A1_sa_only",
    "A2_ca_only",
    "A3_sa_ca",
    "A4_dan_full",
    "B1_heads_1",
    "B2_heads_2",
    "B3_heads_8",
)

GROUP_TABLES = (
    ("Group A：注意力模块与多头约束消融", ("A0_baseline_resnet18", "A1_sa_only", "A2_ca_only", "A3_sa_ca", "A4_dan_full")),
    ("Group B：注意力头数敏感性分析", ("B1_heads_1", "B2_heads_2", "A4_dan_full", "B3_heads_8")),
)


def load_ablation_results(results_dir: Path) -> list[dict]:
    order = {name: i for i, name in enumerate(EXPERIMENT_ORDER)}
    records = [
        json.loads(metrics_file.read_text(encoding="utf-8"))
        for metrics_file in sorted(Path(results_dir).glob("*/metrics.json"))
    ]
    records.sort(key=lambda item: order.get(item["experiment"]["name"], 999))
    return records


def _fmt_pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def _fmt_delta(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value * 100:+.2f}%"


def write_summary_csv(records: list[dict], output_path: Path) -> None:
    baseline = next((r for r in records if r["experiment"]["name"] == "A0_baseline_resnet18"), None)
    base_acc = baseline["test"]["accuracy"] if baseline else None
    base_bacc = baseline["test"]["balanced_accuracy"] if baseline else None

    fieldnames = [
        "group", "name", "title", "attention_mode", "num_head",
        "use_affinity_loss", "use_partition_loss", "weights_source",
        "lr", "head_lr_mult", "params_m", "best_epoch",
        "test_acc", "test_bacc", "delta_test_acc", "delta_test_bacc",
        "test_cls_loss", "total_seconds",
        *[f"recall_{label}" for label in LABELS],
    ]
    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            exp = rec["experiment"]
            proto = rec["protocol"]
            test = rec["test"]
            row = {
                "group": exp["group"],
                "name": exp["name"],
                "title": exp["title"],
                "attention_mode": exp["attention_mode"],
                "num_head": exp["num_head"],
                "use_affinity_loss": exp["use_affinity_loss"],
                "use_partition_loss": exp["use_partition_loss"],
                "weights_source": exp["weights_source"],
                "lr": proto["lr"],
                "head_lr_mult": proto["head_lr_mult"],
                "params_m": round(rec["model_params"] / 1e6, 3),
                "best_epoch": rec["best_epoch"],
                "test_acc": round(test["accuracy"], 6),
                "test_bacc": round(test["balanced_accuracy"], 6),
                "delta_test_acc": "" if base_acc is None else round(test["accuracy"] - base_acc, 6),
                "delta_test_bacc": "" if base_bacc is None else round(test["balanced_accuracy"] - base_bacc, 6),
                "test_cls_loss": round(test["cls_loss"], 6),
                "total_seconds": round(rec["total_seconds"], 2),
            }
            for label in LABELS:
                row[f"recall_{label}"] = round(test["per_class_recall"][label], 6)
            writer.writerow(row)


def write_summary_markdown(records: list[dict], output_path: Path) -> None:
    by_name = {rec["experiment"]["name"]: rec for rec in records}
    baseline = by_name.get("A0_baseline_resnet18")
    base_acc = baseline["test"]["accuracy"] if baseline else None
    base_bacc = baseline["test"]["balanced_accuracy"] if baseline else None
    proto = records[0]["protocol"]

    lines = [
        "# 消融实验记录与汇总报告",
        "",
        f"已完成实验数：**{len(records)} / {len(EXPERIMENT_ORDER)}**",
        f"- 训练协议：`epochs={proto['epochs']}`, `batch_size={proto['batch_size']}`, "
        f"`lr={proto['lr']}`（`StepLR(step_size=10, gamma=0.1)` 阶梯下降）, `seed={proto['seed']}`",
        f"- 数据划分：官方全量训练 `{proto['train_size']}` 张 / 官方测试（兼验证）`{proto['test_size']}` 张",
        "",
    ]

    for heading, names in GROUP_TABLES:
        subset = [by_name[name] for name in names if name in by_name]
        if not subset:
            continue
        lines.extend([
            f"## {heading}",
            "",
            "| 实验 ID | 说明 | 预训练权重 | 头部LR | 注意力 | 头数 | AF | PT | 参数量 | 最佳轮 | Test Acc | Δ Acc | Test BAcc | Δ BAcc | 耗时(min) |",
            "| --- | --- | --- | ---: | --- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for rec in subset:
            exp = rec["experiment"]
            p = rec["protocol"]
            test = rec["test"]
            d_acc = None if base_acc is None else test["accuracy"] - base_acc
            d_bacc = None if base_bacc is None else test["balanced_accuracy"] - base_bacc
            lines.append(
                f"| `{exp['name']}` | {exp['title']} | `{exp['weights_source']}` | {p['head_lr_mult']:.0f}× | "
                f"`{exp['attention_mode']}` | {exp['num_head']} | "
                f"{'✓' if exp['use_affinity_loss'] else '—'} | {'✓' if exp['use_partition_loss'] else '—'} | "
                f"{rec['model_params'] / 1e6:.2f}M | {rec['best_epoch']} | "
                f"**{_fmt_pct(test['accuracy'])}** | {_fmt_delta(d_acc)} | "
                f"**{_fmt_pct(test['balanced_accuracy'])}** | {_fmt_delta(d_bacc)} | {rec['total_seconds'] / 60:.1f} |"
            )
        lines.append("")

    lines.extend([
        "## 官方测试集七类表情召回率",
        "",
        "| 实验 ID | " + " | ".join(LABELS) + " |",
        "| --- | " + " | ".join("---:" for _ in LABELS) + " |",
    ])
    for rec in records:
        cells = " | ".join(_fmt_pct(rec["test"]["per_class_recall"][label]) for label in LABELS)
        lines.append(f"| `{rec['experiment']['name']}` | {cells} |")
    lines.extend([
        "",
        "## 生成图表",
        "- `ablation_loss_curves.png`：各实验逐轮 Train CE Loss 与 Test CE Loss 曲线对比",
        "- `ablation_accuracy_curves.png`：各实验逐轮 Train Acc、Test Acc 与 Test Balanced Acc 曲线对比",
        "- `ablation_comparison.png`：各实验官方测试集 Accuracy 与 Balanced Accuracy 柱状对比",
        "- `per_class_recall.png`：七类表情召回率热图",
        "- `confusion_matrices.png`：各实验官方测试集归一化混淆矩阵总览",
        "- `<实验名>/curves.png`：单个实验独立的 Loss + Accuracy 曲线图",
        "",
    ])

    output_path.write_text("\n".join(lines), encoding="utf-8")


def plot_single_experiment_curves(record: dict, output_path: Path) -> None:
    history = record.get("history", [])
    if not history:
        return
    name = record["experiment"]["name"]
    epochs = [int(r["epoch"]) for r in history]

    figure = Figure(figsize=(11.0, 4.4), layout="constrained")
    ax_loss, ax_acc = figure.subplots(1, 2)

    ax_loss.plot(epochs, [r["train_cls_loss"] for r in history], label="Train CE Loss", color="#146b72", linewidth=1.8)
    ax_loss.plot(epochs, [r["test_cls_loss"] for r in history], label="Test CE Loss", color="#c96b3b", linewidth=1.8)
    ax_loss.plot(epochs, [r["train_loss"] for r in history], label="Train Total Loss", color="#146b72", linestyle="--", alpha=0.6, linewidth=1.2)
    ax_loss.set(title=f"{name} | Loss", xlabel="Epoch", ylabel="Loss")
    ax_loss.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax_loss.grid(axis="y", alpha=0.25)
    ax_loss.legend(frameon=False, fontsize=8.5)

    ax_acc.plot(epochs, [r["train_acc"] for r in history], label="Train Acc", color="#146b72", linewidth=1.8)
    ax_acc.plot(epochs, [r["test_acc"] for r in history], label="Test Acc", color="#c96b3b", linewidth=1.8)
    ax_acc.plot(epochs, [r["test_bacc"] for r in history], label="Test BAcc", color="#5b4b8a", linestyle="--", linewidth=1.6)
    ax_acc.axvline(record["best_epoch"], color="#555555", linestyle=":", alpha=0.6, label=f"Best Epoch ({record['best_epoch']})")
    ax_acc.set(title=f"{name} | Accuracy (Best Test Acc {record['test']['accuracy'] * 100:.2f}%)", xlabel="Epoch", ylabel="Accuracy")
    ax_acc.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax_acc.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax_acc.grid(axis="y", alpha=0.25)
    ax_acc.legend(frameon=False, fontsize=8.5)

    figure.savefig(output_path, dpi=300)


def plot_loss_curves(records: list[dict], output_path: Path) -> None:
    with_history = [r for r in records if r.get("history")]
    if not with_history:
        return
    figure = Figure(figsize=(12.2, 5.0), layout="constrained")
    ax_train, ax_test = figure.subplots(1, 2)
    for rec in with_history:
        name = rec["experiment"]["name"]
        history = rec["history"]
        epochs = [int(r["epoch"]) for r in history]
        ax_train.plot(epochs, [r["train_cls_loss"] for r in history], label=name, linewidth=1.6)
        ax_test.plot(epochs, [r["test_cls_loss"] for r in history], label=name, linewidth=1.6)

    ax_train.set(title="Training CE Loss by Epoch", xlabel="Epoch", ylabel="CE Loss")
    ax_train.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax_train.grid(axis="y", alpha=0.25)

    ax_test.set(title="Test CE Loss by Epoch", xlabel="Epoch", ylabel="CE Loss")
    ax_test.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax_test.grid(axis="y", alpha=0.25)
    ax_test.legend(frameon=False, fontsize=8, loc="best")
    figure.savefig(output_path, dpi=300)


def plot_accuracy_curves(records: list[dict], output_path: Path) -> None:
    with_history = [r for r in records if r.get("history")]
    if not with_history:
        return
    figure = Figure(figsize=(15.5, 4.8), layout="constrained")
    ax_tr, ax_te, ax_tb = figure.subplots(1, 3)
    for rec in with_history:
        name = rec["experiment"]["name"]
        history = rec["history"]
        epochs = [int(r["epoch"]) for r in history]
        ax_tr.plot(epochs, [r["train_acc"] for r in history], label=name, linewidth=1.6)
        ax_te.plot(epochs, [r["test_acc"] for r in history], label=name, linewidth=1.6)
        ax_tb.plot(epochs, [r["test_bacc"] for r in history], label=name, linewidth=1.6)

    for ax, title, ylabel in (
        (ax_tr, "Training Accuracy", "Accuracy"),
        (ax_te, "Test Accuracy", "Accuracy"),
        (ax_tb, "Test Balanced Accuracy", "Balanced Accuracy"),
    ):
        ax.set(title=title, xlabel="Epoch", ylabel=ylabel)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(axis="y", alpha=0.25)

    ax_tb.legend(frameon=False, fontsize=8, loc="lower right")
    figure.savefig(output_path, dpi=300)


def plot_metric_comparison(records: list[dict], output_path: Path) -> None:
    names = [rec["experiment"]["name"] for rec in records]
    accs = [rec["test"]["accuracy"] for rec in records]
    baccs = [rec["test"]["balanced_accuracy"] for rec in records]

    y = np.arange(len(names))
    height = 0.36
    figure = Figure(figsize=(10.5, max(4.0, 0.58 * len(names) + 1.8)), layout="constrained")
    ax = figure.subplots()

    bars_acc = ax.barh(y - height / 2, accs, height=height, label="Test Accuracy", color="#146b72")
    bars_bacc = ax.barh(y + height / 2, baccs, height=height, label="Test Balanced Accuracy", color="#c96b3b")

    baseline = next((r for r in records if r["experiment"]["name"] == "A0_baseline_resnet18"), None)
    if baseline:
        ax.axvline(baseline["test"]["accuracy"], color="#146b72", linestyle="--", alpha=0.35, linewidth=1.1)
        ax.axvline(baseline["test"]["balanced_accuracy"], color="#c96b3b", linestyle="--", alpha=0.35, linewidth=1.1)

    for bars in (bars_acc, bars_bacc):
        for bar in bars:
            w = bar.get_width()
            ax.text(min(w + 0.008, 0.995), bar.get_y() + bar.get_height() / 2, f"{w * 100:.2f}%",
                    va="center", ha="left", fontsize=8.5)

    ax.set_yticks(y, labels=names)
    ax.invert_yaxis()
    ax.set_xlim(0.0, min(1.05, max(max(accs), max(baccs)) + 0.12))
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set(title="RAF-DB Ablation Comparison (Official Test Split)", xlabel="Score")
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower right")
    figure.savefig(output_path, dpi=300)


def plot_per_class_recall(records: list[dict], output_path: Path) -> None:
    names = [rec["experiment"]["name"] for rec in records]
    matrix = np.array(
        [[rec["test"]["per_class_recall"][label] for label in LABELS] for rec in records],
        dtype=float,
    )

    figure = Figure(figsize=(8.6, max(3.6, 0.48 * len(names) + 1.8)), layout="constrained")
    ax = figure.subplots()
    image = ax.imshow(matrix, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
    figure.colorbar(image, ax=ax, fraction=0.04, format=PercentFormatter(1.0), label="Recall")
    ax.set(
        title="Per-Class Recall on RAF-DB Official Test Set",
        xticks=range(len(LABELS)),
        yticks=range(len(names)),
        xticklabels=LABELS,
        yticklabels=names,
    )
    ax.tick_params(axis="x", labelrotation=30)
    for row, col in np.ndindex(matrix.shape):
        value = matrix[row, col]
        ax.text(col, row, f"{value * 100:.1f}%", ha="center", va="center",
                fontsize=8.5, color="white" if value >= 0.6 else "#162534")
    figure.savefig(output_path, dpi=300)


def plot_confusion_matrices(records: list[dict], output_path: Path) -> None:
    count = len(records)
    cols = min(4, count)
    rows = math.ceil(count / cols)
    figure = Figure(figsize=(4.2 * cols, 4.0 * rows), layout="constrained")
    axes = np.atleast_1d(figure.subplots(rows, cols)).ravel()

    short_labels = ["Sur", "Fea", "Dis", "Hap", "Sad", "Ang", "Neu"]
    for ax, rec in zip(axes, records):
        matrix = np.array(rec["test"]["confusion_matrix"], dtype=float)
        fractions = matrix / matrix.sum(axis=1, keepdims=True)
        ax.imshow(fractions, cmap="Blues", vmin=0.0, vmax=1.0)
        name = rec["experiment"]["name"]
        acc = rec["test"]["accuracy"] * 100
        bacc = rec["test"]["balanced_accuracy"] * 100
        ax.set(
            title=f"{name}\nAcc {acc:.2f}% | BAcc {bacc:.2f}%",
            xticks=range(len(LABELS)),
            yticks=range(len(LABELS)),
            xticklabels=short_labels,
            yticklabels=short_labels,
        )
        ax.tick_params(axis="x", labelrotation=35, labelsize=8)
        ax.tick_params(axis="y", labelsize=8)
        for r, c in np.ndindex(fractions.shape):
            val = fractions[r, c]
            ax.text(c, r, f"{val * 100:.0f}", ha="center", va="center",
                    fontsize=7, color="white" if val >= 0.55 else "#162534")

    for ax in axes[count:]:
        ax.set_visible(False)

    figure.savefig(output_path, dpi=250)


def summarize_ablation_dir(results_dir: Path) -> list[dict]:
    results_dir = Path(results_dir).resolve()
    records = load_ablation_results(results_dir)
    if not records:
        print(f"未在 {results_dir} 找到已完成的 metrics.json。")
        return []

    for rec in records:
        exp_dir = results_dir / rec["experiment"]["name"]
        plot_single_experiment_curves(rec, exp_dir / "curves.png")

    write_summary_csv(records, results_dir / "summary.csv")
    write_summary_markdown(records, results_dir / "summary.md")
    plot_loss_curves(records, results_dir / "ablation_loss_curves.png")
    plot_accuracy_curves(records, results_dir / "ablation_accuracy_curves.png")
    plot_metric_comparison(records, results_dir / "ablation_comparison.png")
    plot_per_class_recall(records, results_dir / "per_class_recall.png")
    plot_confusion_matrices(records, results_dir / "confusion_matrices.png")
    print(f"已汇总 {len(records)} 项消融实验结果至：{results_dir}")
    return records


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="汇总已完成的消融实验结果并绘制对比图表")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="消融实验结果目录")
    args = parser.parse_args(argv)
    summarize_ablation_dir(args.results_dir)


if __name__ == "__main__":
    main()
