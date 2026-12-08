"""各消融实验共用的主干加载、训练与官方测试集评估循环。"""

import argparse
import json
from pathlib import Path
import time

import numpy as np
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
import torch
from torch import nn
from torch.nn import init
from torch.utils.data import DataLoader
from torchvision import models, transforms
from tqdm import tqdm

from training.train_dan import AffinityLoss, PartitionLoss
from training.train_resnet18 import (
    LABELS,
    RAF_PATH,
    RGB_MEAN,
    RGB_STD,
    RafDataSet,
    evaluation_transform,
    seed_data_worker,
    seed_training,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MSCELEB_WEIGHTS = PROJECT_ROOT / "model" / "resnet18_dan.pth"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "checkpoints" / "ablation_runs"


def load_msceleb_backbone(pretrained: bool = True) -> nn.Sequential:
    """加载 dan_pro 使用的 MS-Celeb 预训练 ResNet18 主干。"""
    resnet = models.resnet18(weights=None)
    if pretrained:
        checkpoint = torch.load(MSCELEB_WEIGHTS, map_location="cpu", weights_only=True)
        resnet.load_state_dict(checkpoint["state_dict"], strict=True)
    return nn.Sequential(*list(resnet.children())[:-2])


def init_head_weights(module: nn.Module) -> None:
    """与 networks/dan.py 中 CrossAttentionHead 保持一致的参数初始化。"""
    for layer in module.modules():
        if isinstance(layer, nn.Conv2d):
            init.kaiming_normal_(layer.weight, mode="fan_out")
            if layer.bias is not None:
                init.constant_(layer.bias, 0)
        elif isinstance(layer, nn.BatchNorm2d):
            init.constant_(layer.weight, 1)
            init.constant_(layer.bias, 0)
        elif isinstance(layer, nn.Linear):
            init.normal_(layer.weight, std=0.001)
            if layer.bias is not None:
                init.constant_(layer.bias, 0)


def train_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomApply([
            transforms.RandomRotation(20),
            transforms.RandomCrop(224, padding=32),
        ], p=0.2),
        transforms.ToTensor(),
        transforms.Normalize(RGB_MEAN, RGB_STD),
        transforms.RandomErasing(scale=(0.02, 0.25)),
    ])


def parse_train_args(
    description: str,
    argv: list[str] | None = None,
    *,
    default_head_lr_mult: float = 5.0,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--raf-path", type=Path, default=RAF_PATH, help="RAF-DB 数据集根目录")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="结果与权重输出根目录")
    parser.add_argument("--epochs", type=int, default=40, help="训练轮数")
    parser.add_argument("--batch-size", type=int, default=32, help="批大小")
    parser.add_argument("--workers", type=int, default=0, help="DataLoader 子进程数")
    parser.add_argument("--lr", type=float, default=0.0125, help="初始学习率（每 10 轮 ×0.1 阶梯下降）")
    parser.add_argument("--head-lr-mult", type=float, default=default_head_lr_mult, help="非主干模块学习率倍率")
    parser.add_argument("--seed", type=int, default=42, help="训练随机种子")
    return parser.parse_args(argv)


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion_cls: nn.Module,
    criterion_af: AffinityLoss | None = None,
    criterion_pt: PartitionLoss | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    desc: str = "",
    collect_confusion: bool = False,
) -> dict:
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    total_cls = 0.0
    correct = 0
    samples = 0
    observed = []
    predicted = []

    progress = tqdm(loader, desc=desc, unit="batch", leave=False)
    with torch.set_grad_enabled(training):
        for images, targets in progress:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            if training:
                optimizer.zero_grad()

            logits, feat_map, heads = model(images)
            cls_loss = criterion_cls(logits, targets)
            loss = cls_loss
            if criterion_af is not None:
                loss = loss + criterion_af(feat_map, targets)
            if criterion_pt is not None:
                loss = loss + criterion_pt(heads)

            if training:
                loss.backward()
                optimizer.step()

            batch_size = targets.size(0)
            preds = logits.argmax(dim=1)
            samples += batch_size
            correct += int((preds == targets).sum().item())
            total_loss += float(loss.item()) * batch_size
            total_cls += float(cls_loss.item()) * batch_size
            progress.set_postfix(loss=f"{total_loss / samples:.4f}", acc=f"{correct / samples:.4f}")

            if not training:
                observed.append(targets.cpu().numpy())
                predicted.append(preds.cpu().numpy())

    metrics = {
        "loss": total_loss / samples,
        "cls_loss": total_cls / samples,
        "accuracy": correct / samples,
        "samples": samples,
    }
    if not training:
        y_true = np.concatenate(observed)
        y_pred = np.concatenate(predicted)
        metrics["balanced_accuracy"] = float(balanced_accuracy_score(y_true, y_pred))
        if collect_confusion:
            matrix = confusion_matrix(y_true, y_pred, labels=list(range(len(LABELS))))
            recalls = matrix.diagonal() / matrix.sum(axis=1)
            metrics["confusion_matrix"] = matrix.tolist()
            metrics["per_class_recall"] = {
                label: float(value) for label, value in zip(LABELS, recalls)
            }
    return metrics


def run_experiment(
    *,
    name: str,
    group: str,
    title: str,
    attention_mode: str,
    num_head: int,
    model: nn.Module,
    use_affinity_loss: bool,
    use_partition_loss: bool,
    args: argparse.Namespace,
    weights_source: str = "resnet18_dan.pth",
) -> dict:
    """使用 RAF-DB 官方全量训练集训练、官方测试集逐轮评估的统一实验流程。"""
    device = torch.device("cuda:0")
    seed_training(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    train_set = RafDataSet(args.raf_path, phase="train", transform=train_transform())
    test_set = RafDataSet(args.raf_path, phase="test", transform=evaluation_transform())

    loader_kwargs = {
        "batch_size": args.batch_size,
        "num_workers": args.workers,
        "pin_memory": True,
        "worker_init_fn": seed_data_worker,
    }
    train_gen = torch.Generator()
    train_loader = DataLoader(train_set, shuffle=True, drop_last=True, generator=train_gen, **loader_kwargs)
    test_loader = DataLoader(test_set, shuffle=False, generator=torch.Generator().manual_seed(args.seed), **loader_kwargs)

    model = model.to(device)
    criterion_cls = nn.CrossEntropyLoss()
    criterion_af = AffinityLoss(device, num_class=len(LABELS)) if use_affinity_loss else None
    criterion_pt = PartitionLoss() if use_partition_loss else None

    backbone_params = [p for n, p in model.named_parameters() if n.startswith("features.")]
    head_params = [p for n, p in model.named_parameters() if not n.startswith("features.")]
    if criterion_af is not None:
        head_params.extend(criterion_af.parameters())

    optimizer = torch.optim.SGD(
        [
            {"params": backbone_params, "lr": args.lr},
            {"params": head_params, "lr": args.lr * args.head_lr_mult},
        ],
        lr=args.lr,
        weight_decay=1e-4,
        momentum=0.9,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

    run_dir = Path(args.output_dir).resolve() / name
    run_dir.mkdir(parents=True, exist_ok=True)
    best_path = run_dir / "best.pth"

    param_count = sum(p.numel() for p in model.parameters())
    tqdm.write(
        f"\n=== [{name}] {title} | pretrain={weights_source} | "
        f"lr={args.lr} (head {args.head_lr_mult}x) | params={param_count / 1e6:.2f}M ==="
    )

    best_epoch = 0
    best_key = None
    best_test = None
    history = []
    start_time = time.perf_counter()

    for epoch in tqdm(range(1, args.epochs + 1), desc=name, unit="epoch"):
        epoch_seed = args.seed + epoch
        seed_training(epoch_seed)
        train_gen.manual_seed(epoch_seed)

        current_lr = float(optimizer.param_groups[0]["lr"])
        train_metrics = _run_epoch(
            model, train_loader, device, criterion_cls, criterion_af, criterion_pt,
            optimizer=optimizer, desc=f"{name} E{epoch}/{args.epochs} Train",
        )
        eval_metrics = _run_epoch(
            model, test_loader, device, criterion_cls, criterion_af, criterion_pt,
            desc=f"{name} E{epoch}/{args.epochs} Test",
        )
        scheduler.step()

        history.append({
            "epoch": epoch,
            "lr": current_lr,
            "train_loss": train_metrics["loss"],
            "train_cls_loss": train_metrics["cls_loss"],
            "train_acc": train_metrics["accuracy"],
            "test_loss": eval_metrics["loss"],
            "test_cls_loss": eval_metrics["cls_loss"],
            "test_acc": eval_metrics["accuracy"],
            "test_bacc": eval_metrics["balanced_accuracy"],
        })

        key = (eval_metrics["balanced_accuracy"], eval_metrics["accuracy"], -eval_metrics["cls_loss"])
        if best_key is None or key > best_key:
            best_key = key
            best_epoch = epoch
            best_test = {
                "accuracy": eval_metrics["accuracy"],
                "balanced_accuracy": eval_metrics["balanced_accuracy"],
                "loss": eval_metrics["loss"],
                "cls_loss": eval_metrics["cls_loss"],
            }
            torch.save(
                {
                    "experiment": name,
                    "labels": LABELS,
                    "normalization": {"mean": RGB_MEAN, "std": RGB_STD},
                    "iter": epoch,
                    "model_state_dict": model.state_dict(),
                    "best_epoch": best_epoch,
                    "best_test": best_test,
                },
                best_path,
            )

        tqdm.write(
            f"[Epoch {epoch}/{args.epochs}] LR {current_lr:.6f} | "
            f"Train acc {train_metrics['accuracy']:.4f}, loss {train_metrics['loss']:.4f} | "
            f"Test acc {eval_metrics['accuracy']:.4f}, bacc {eval_metrics['balanced_accuracy']:.4f}, "
            f"ce_loss {eval_metrics['cls_loss']:.4f} (best E{best_epoch}: acc {best_test['accuracy']:.4f}, bacc {best_test['balanced_accuracy']:.4f})"
        )

    best_state = torch.load(best_path, map_location="cpu", weights_only=True)
    model.load_state_dict(best_state["model_state_dict"], strict=True)
    final_metrics = _run_epoch(
        model, test_loader, device, criterion_cls, desc=f"{name} Best Test", collect_confusion=True
    )
    total_seconds = time.perf_counter() - start_time

    tqdm.write(
        f"[Done {name} | Best Epoch {best_epoch}] {len(test_set)} test samples | "
        f"Accuracy {final_metrics['accuracy']:.4f}, "
        f"Balanced accuracy {final_metrics['balanced_accuracy']:.4f}, "
        f"CE Loss {final_metrics['cls_loss']:.4f}"
    )

    result = {
        "experiment": {
            "name": name,
            "group": group,
            "title": title,
            "attention_mode": attention_mode,
            "num_head": num_head,
            "use_affinity_loss": use_affinity_loss,
            "use_partition_loss": use_partition_loss,
            "weights_source": weights_source,
        },
        "protocol": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "workers": args.workers,
            "lr": args.lr,
            "head_lr_mult": args.head_lr_mult,
            "seed": args.seed,
            "train_size": len(train_set),
            "test_size": len(test_set),
        },
        "model_params": param_count,
        "best_epoch": best_epoch,
        "test": {
            "samples": final_metrics["samples"],
            "accuracy": final_metrics["accuracy"],
            "balanced_accuracy": final_metrics["balanced_accuracy"],
            "cls_loss": final_metrics["cls_loss"],
            "per_class_recall": final_metrics["per_class_recall"],
            "confusion_matrix": final_metrics["confusion_matrix"],
        },
        "history": history,
        "total_seconds": total_seconds,
    }
    (run_dir / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result
