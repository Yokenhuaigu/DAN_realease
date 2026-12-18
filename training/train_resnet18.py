# =============================================================================
# ResNet18 在 RAF-DB 数据集上的训练入口
# =============================================================================
# 职责分工：
#   networks/resnet18.py：定义 ResNet18 主干、全局平均池化和七分类层。
#   本文件：负责数据读取、训练、验证和 checkpoint 保存。
#
# 整体数据流：
#   对齐后的人脸图片 -> 数据预处理 -> ResNet18 主干
#                  -> 全局平均池化 -> 全连接分类层 -> 七类表情分数
#
# 整体训练流程：
#   解析参数 -> 创建模型 -> 构建 DataLoader -> 配置损失与优化器
#            -> 冻结至 layer3，每轮在 RAF-DB 官方测试集上验证
#            -> 用训练集为末轮模型校准 layer4 的 BN，重新加载并复测
#   DAN 的 --matched-baseline 和旧版全量微调续训继续使用原先的训练流程。
#
# 下文尺寸约定：B 为当前 batch 的样本数量，C 为类别数量，默认为 7。

# =============================================================================
# 1. 依赖导入
# =============================================================================
import argparse
import csv
import json
from pathlib import Path
import random
import sys
from tempfile import mkdtemp

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.utils.data as data
from tqdm import tqdm
from torchvision import transforms

from networks.resnet18 import IMAGENET_WEIGHTS, ResNet18
from utils.gpu_runtime import require_cuda


# =============================================================================
# 2. 全局设置
# =============================================================================
RAF_PATH = PROJECT_ROOT / "datasets" / "raf-basic"
DEFAULT_LR = 0.0125
VALIDATION_SPLIT = "test"
LABELS = ("surprise", "fear", "disgust", "happiness", "sadness", "anger", "neutral")
RGB_MEAN = (0.405, 0.496, 0.455)
RGB_STD = (0.229, 0.254, 0.225)

# 上面的默认值也由 DAN、消融和旧权重推理使用。新 ResNet18 单独指定 ImageNet 归一化。
_RESNET_NORMALIZATION = {"mean": (0.485, 0.456, 0.406), "std": (0.229, 0.224, 0.225)}


# =============================================================================
# 3. 命令行参数：配置数据路径、batch 大小、学习率和训练轮数
# =============================================================================
def parse_args():
    parser = argparse.ArgumentParser(description="Train the ResNet18 RAF-DB baseline.")

    # 数据集根目录：读取时会继续拼接 EmoLabel 和 Image/aligned 等子路径。
    parser.add_argument(
        '--raf_path', type=Path, default=RAF_PATH,
        help='RAF-DB dataset path.'
    )

    # 每个 batch 的图片数量，以及 SGD 优化器使用的初始学习率。
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size.')
    parser.add_argument(
        '--lr', type=float, default=DEFAULT_LR, help='Initial learning rate for sgd.'
    )

    # workers 为数据加载子进程数量；epochs 为完整遍历训练集的轮数。
    parser.add_argument(
        '--workers', default=2, type=int, help='Number of data loading workers.'
    )
    parser.add_argument('--epochs', type=int, default=40, help='Total training epochs.')
    add_protocol_arguments(parser, PROJECT_ROOT / 'checkpoints' / 'resnet18_runs')
    return parser.parse_args()


def add_protocol_arguments(parser, checkpoint_dir):
    parser.add_argument('--seed', type=int, default=42, help='Random seed for training.')
    parser.add_argument('--checkpoint-dir', type=Path, default=checkpoint_dir,
                        help='Parent directory for a new run.')
    parser.add_argument('--resume', type=Path, help="Resume from a previous run's last.pth.")
    parser.add_argument('--skip-test', action='store_true',
                        help='Skip the final summary of validation on the official test split.')

# =============================================================================
# 4. RafDataSet：读取表情标签，定位图片，并返回单个样本
# =============================================================================
class RafDataSet(data.Dataset):
    # phase 表示 RAF-DB 的官方划分，训练用 train，验证用 test。
    # transform 用于指定当前数据集使用的预处理或随机增强操作。
    def __init__(self, raf_path, phase, transform=None):
        import pandas as pd

        self.phase = phase
        self.transform = transform
        self.raf_path = Path(raf_path)

        # 标签文件没有表头，每行是以空格分隔的图片文件名和表情编号。
        df = pd.read_csv(
            self.raf_path / 'EmoLabel' / 'list_patition_label.txt',
            sep=r'\s+', header=None, names=['name', 'label']
        )

        # 根据文件名中的 train/test 前缀筛选，沿用数据集原有划分。
        self.data = df[df['name'].str.startswith(f'{phase}_')]

        file_names = self.data.loc[:, 'name'].values

        # 将原始 1~7 标签转换为 0~6，作为交叉熵使用的类别索引。
        self.label = self.data['label'].to_numpy(dtype=np.int64) - 1

        # 标签文件中的名称对应原始图片，实际读取对齐后的人脸图片。
        # 例如：train_00001.jpg -> Image/aligned/train_00001_aligned.jpg。
        aligned = self.raf_path / 'Image' / 'aligned'
        self.file_paths = [aligned / f"{Path(name).stem}_aligned.jpg" for name in file_names]

    def __len__(self):
        # 返回当前划分的样本数量，供 DataLoader 和准确率计算使用。
        return len(self.file_paths)

    def __getitem__(self, idx):
        # 按索引读取图片，统一转为 RGB 三通道，并取得对应标签。
        path = self.file_paths[idx]
        with Image.open(path) as file:
            image = file.convert('RGB')
        label = self.label[idx]

        # 训练与验证复用读取逻辑，通过传入不同 transform 区分处理方式。
        if self.transform is not None:
            image = self.transform(image)

        # 使用下方配置后，image 为 [3, 224, 224]，label 为单个类别索引。
        return image, label


# =============================================================================
# 5. 训练数据、指标与 checkpoint
# =============================================================================
def evaluation_transform(mean=RGB_MEAN, std=RGB_STD):
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


def training_datasets(raf_path):
    return _datasets(raf_path, RGB_MEAN, RGB_STD)


def _datasets(raf_path, mean, std):
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomApply([
            transforms.RandomRotation(20),
            transforms.RandomCrop(224, padding=32),
        ], p=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
        transforms.RandomErasing(scale=(0.02, 0.25)),
    ])
    train = RafDataSet(raf_path, phase="train", transform=train_transform)
    val = RafDataSet(raf_path, phase=VALIDATION_SPLIT, transform=evaluation_transform(mean, std))
    return train, val


def seed_training(seed):
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)


def seed_data_worker(_worker_id):
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)


def run_epoch(model, loader, criterion, device, optimizer=None, *, desc=None, frozen_layers=()):
    training = optimizer is not None
    model.train(training)
    # train() 会递归开启 BN 更新，每轮都要重新锁定冻结层的运行统计量。
    for layer in frozen_layers:
        layer.eval()
    total_loss = 0.0
    correct = 0
    samples = 0
    observed = []
    predicted = []
    with (
        tqdm(
            loader, desc=desc, unit="batch", dynamic_ncols=True, leave=False, disable=None,
        ) as batches,
        torch.set_grad_enabled(training),
    ):
        for images, targets in batches:
            images, targets = images.to(device), targets.to(device)
            if training:
                optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, targets)
            if training:
                loss.backward()
                optimizer.step()
            predictions = logits.argmax(dim=1)
            batch_size = targets.size(0)
            total_loss += loss.item() * batch_size
            samples += batch_size
            correct += (predictions == targets).sum().item()
            if not training:
                observed.append(targets.cpu().numpy())
                predicted.append(predictions.cpu().numpy())

    result = {"accuracy": correct / samples, "loss": total_loss / samples}
    if not training:
        from sklearn.metrics import balanced_accuracy_score

        result["balanced_accuracy"] = float(balanced_accuracy_score(
            np.concatenate(observed), np.concatenate(predicted),
        ))
    return result


def selection_key(metrics):
    return metrics["balanced_accuracy"], metrics["accuracy"], -metrics["loss"]


def make_optimizer_and_scheduler(parameters, lr):
    optimizer = torch.optim.SGD(parameters, lr=lr, weight_decay=1e-4, momentum=0.9)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
    return optimizer, scheduler


def best_checkpoint(state):
    return {key: value for key, value in state.items()
            if key not in ("optimizer_state_dict", "scheduler_state_dict")}


def load_resume(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    selected = best_checkpoint(state) if state["iter"] == state["best_epoch"] else torch.load(
        path.with_name("best.pth"), map_location="cpu", weights_only=True
    )
    return state, selected


class _EpochDataset(data.Dataset):
    """持久化加载进程在每轮首次取样时，按轮次和进程编号重置增强随机流。"""

    def __init__(self, dataset):
        self.dataset = dataset
        self.epoch_seed = None

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, key):
        epoch_seed, index = key
        if self.epoch_seed != epoch_seed:
            worker = data.get_worker_info()
            worker_id = worker.id if worker is not None else 0
            torch.random.default_generator.manual_seed(epoch_seed * 100 + worker_id)
            self.epoch_seed = epoch_seed
        return self.dataset[index]


class _EpochOrder(data.Sampler):
    def __init__(self, size):
        self.size = size
        self.epoch_seed = 0

    def __len__(self):
        return self.size

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.epoch_seed)
        for index in torch.randperm(self.size, generator=generator).tolist():
            yield self.epoch_seed, index


class _ResNetValidationBatches:
    """复现独立版的逐轮验证：缓存缩放后的字节图像，在设备上执行 FP32 归一化。"""

    def __init__(self, raf_path, batch_size, device):
        transform = transforms.Compose([transforms.Resize((224, 224)), transforms.PILToTensor()])
        dataset = RafDataSet(raf_path, VALIDATION_SPLIT, transform)
        self.batches = list(data.DataLoader(dataset, batch_size=batch_size, shuffle=False))
        self.device = device
        self.mean = torch.tensor(_RESNET_NORMALIZATION["mean"], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(_RESNET_NORMALIZATION["std"], device=device).view(1, 3, 1, 1)

    def __len__(self):
        return len(self.batches)

    def __iter__(self):
        for pixels, labels in self.batches:
            images = pixels.to(self.device).float().div_(255).sub_(self.mean).div_(self.std)
            yield images, labels


@torch.no_grad()
def _calibrate_resnet(model, args, device):
    """只用无增强的训练图像重估 layer4 的 BN。last.pth 保留原始续训状态。"""
    train = RafDataSet(args.raf_path, "train", evaluation_transform(**_RESNET_NORMALIZATION))
    loader = data.DataLoader(
        train, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
        pin_memory=True, generator=torch.Generator().manual_seed(args.seed),
    )
    model.eval()
    bn_layers = [m for m in model.features[7].modules() if isinstance(m, nn.BatchNorm2d)]
    for layer in bn_layers:
        layer.reset_running_stats()
        layer.train()
    total = 0
    for images, _ in tqdm(loader, desc="Calibrate layer4 BN", leave=False, disable=None):
        # 按样本数量加权，避免最后一个小批次与完整批次权重相同。
        for layer in bn_layers:
            layer.momentum = len(images) / (total + len(images))
        model(images.to(device))
        total += len(images)
    model.eval()
    if total != len(train) or not total or not bn_layers:
        raise RuntimeError("ResNet18 BN 校准未完成。")
    return {"split": "train", "samples": total, "stage": "layer4", "bn_layers": len(bn_layers)}


@torch.inference_mode()
def _verify_resnet(checkpoint, val, batch_size, device):
    """用保存的最终模型重新预测，逐张记录 1～7 类标签。"""
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = ResNet18(num_class=len(LABELS), pretrained=False)
    model.load_state_dict(state["model_state_dict"], strict=True)
    model.to(device).eval()
    loader = data.DataLoader(val, batch_size=batch_size, shuffle=False)
    predictions = torch.cat([model(x.to(device)).argmax(1).cpu() for x, _ in loader])
    labels = torch.as_tensor(val.label)
    n = len(LABELS)
    matrix = torch.bincount(labels * n + predictions, minlength=n*n).view(n, n)
    correct = int(matrix.diag().sum())
    support = matrix.sum(1)
    present = support > 0
    balanced = (matrix.diag()[present].double() / support[present]).mean().item()
    with (checkpoint.parent / "predictions.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "true_class_1_to_7", "predicted_class_1_to_7", "correct"])
        for path, y, pred in zip(val.file_paths, labels.tolist(), predictions.tolist(), strict=True):
            writer.writerow([path.name, y + 1, pred + 1, int(y == pred)])
    return {
        "checkpoint": checkpoint.name, "epoch": state["iter"], "labels": LABELS,
        "before_calibration": state["before_calibration"],
        "test_correct": correct, "test_samples": len(val), "test_accuracy": correct / len(val),
        "balanced_accuracy": balanced, "confusion_matrix": matrix.tolist(),
    }


def run_training(args=None, *, model_factory=None, model_name="ResNet18"):
    args = parse_args() if args is None else args

    device = require_cuda()
    seed_training(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    resumed = previous_best = None
    if args.resume is not None:
        resumed, previous_best = load_resume(Path(args.resume))

    # DAN 通过 model_factory 传入网络，即使是相同主干也不应用 ResNet18 的冻结和校准。
    factory = ResNet18 if model_factory is None else model_factory
    model = factory(num_class=len(LABELS), pretrained=resumed is None).to(device)
    freeze3 = (
        model_factory is None and model_name == "ResNet18" and hasattr(model, "features")
        and (resumed is None or resumed.get("training_protocol") == "freeze3")
    )
    frozen_layers = ()
    if freeze3:
        frozen_layers = tuple(model.features[:7])
        for layer in frozen_layers:
            layer.requires_grad_(False)
        train, val = _datasets(args.raf_path, **_RESNET_NORMALIZATION)
        tqdm.write("ResNet18: freeze through layer3, train layer4 + fc, calibrate final BN.")
    else:
        train, val = training_datasets(args.raf_path)
    tqdm.write(
        f"Training size: {len(train)}. Validation size (official test split): {len(val)}. "
        f"Seed: {args.seed}."
    )
    loader_options = {
        "batch_size": args.batch_size,
        "num_workers": args.workers,
        "pin_memory": True,
    }
    train_generator = torch.Generator()
    if freeze3:
        loader_options["persistent_workers"] = args.workers > 0
        order = _EpochOrder(len(train))
        train_loader = data.DataLoader(
            _EpochDataset(train), sampler=order, generator=train_generator.manual_seed(args.seed),
            **loader_options,
        )
        val_loader = _ResNetValidationBatches(args.raf_path, args.batch_size, device)
    else:
        train_loader = data.DataLoader(train, shuffle=True, generator=train_generator, **loader_options)
        val_loader = data.DataLoader(val, generator=torch.Generator().manual_seed(args.seed), **loader_options)

    criterion = nn.CrossEntropyLoss()
    parameters = model.parameters()
    if freeze3:
        parameters = [p for p in parameters if p.requires_grad]
    optimizer, scheduler = make_optimizer_and_scheduler(parameters, args.lr)

    start_epoch = 1
    best_validation = None
    if resumed is not None:
        if freeze3 and args.epochs <= resumed["iter"]:
            raise ValueError("--epochs 必须大于已完成的轮数，才能继续冻结训练。")
        start_epoch = resumed["iter"] + 1
        best_epoch, best_validation = resumed["best_epoch"], resumed["best_validation"]
        if previous_best.get("validation_split") != VALIDATION_SPLIT:
            # 旧 checkpoint 的最佳指标来自训练集内部划分，先在官方测试集重新计算。
            model.load_state_dict(previous_best["model_state_dict"])
            best_validation = run_epoch(model, val_loader, criterion, device, desc="Revalidate best")
            previous_best.update(
                validation_split=VALIDATION_SPLIT, validation=best_validation,
                best_validation=best_validation,
            )
        model.load_state_dict(resumed["model_state_dict"])
        optimizer.load_state_dict(resumed["optimizer_state_dict"])
        scheduler.load_state_dict(resumed["scheduler_state_dict"])
        del resumed

    # 新训练和续训各自写入独立的运行目录，历史实验及原运行保留。
    checkpoint_dir = Path(args.checkpoint_dir).resolve()
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    run_dir = Path(mkdtemp(prefix=f"{model_name.lower()}_", dir=checkpoint_dir))
    best_path = run_dir / "best.pth"
    last_path = run_dir / "last.pth"
    if previous_best is not None:
        torch.save(previous_best, best_path)
        del previous_best
    tqdm.write(f"Checkpoint directory: {run_dir}.")

    for epoch in range(start_epoch, args.epochs + 1):
        # 按轮次设置随机流，使从 last.pth 开始的下一轮与连续运行一致。
        epoch_seed = args.seed + epoch
        seed_training(epoch_seed)
        if freeze3:
            order.epoch_seed = epoch_seed
        else:
            train_generator.manual_seed(epoch_seed)
        learning_rate = optimizer.param_groups[0]["lr"]
        epoch_desc = f"Epoch {epoch}/{args.epochs}"
        trained = run_epoch(
            model, train_loader, criterion, device, optimizer, desc=f"{epoch_desc} Train",
            frozen_layers=frozen_layers,
        )
        validation = run_epoch(model, val_loader, criterion, device, desc=f"{epoch_desc} Validation")
        scheduler.step()
        if freeze3:
            improved = best_validation is None or validation["accuracy"] > best_validation["accuracy"]
        else:
            improved = best_validation is None or selection_key(validation) > selection_key(best_validation)
        if improved:
            best_epoch, best_validation = epoch, validation
        state = {
            "model": model_name,
            "labels": LABELS,
            "normalization": {"mean": RGB_MEAN, "std": RGB_STD},
            "iter": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "validation_split": VALIDATION_SPLIT,
            "validation": validation,
            "best_epoch": best_epoch,
            "best_validation": best_validation,
        }
        if freeze3:
            state.update(training_protocol="freeze3", normalization=_RESNET_NORMALIZATION)
            fields = ["epoch", "lr", "train_accuracy", "train_loss", "test_correct",
                      "test_accuracy", "balanced_accuracy", "test_loss"]
            with (run_dir / "metrics.csv").open("a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                if epoch == start_epoch:
                    writer.writerow(fields)
                writer.writerow([epoch, learning_rate, trained["accuracy"], trained["loss"],
                                 round(validation["accuracy"] * len(val)), validation["accuracy"],
                                 validation["balanced_accuracy"], validation["loss"]])
        torch.save(state, last_path)
        if improved:
            torch.save(best_checkpoint(state), best_path)
        tqdm.write(
            f"[Epoch {epoch}] Training accuracy {trained['accuracy']:.4f}, "
            f"loss {trained['loss']:.4f}, LR {learning_rate:.6f}. "
            f"Validation accuracy {validation['accuracy']:.4f}, "
            f"balanced accuracy {validation['balanced_accuracy']:.4f}, "
            f"loss {validation['loss']:.4f}. Best epoch {best_epoch}."
        )

    if freeze3 and start_epoch <= args.epochs:
        # 校准只作用于末轮模型，保留 best.pth、last.pth，避免混淆校准前后指标。
        del train_loader, val_loader
        calibration = _calibrate_resnet(model, args, device)
        final_path = run_dir / "calibrated.pth"
        torch.save({
            "model": model_name, "labels": LABELS, "iter": args.epochs,
            "normalization": _RESNET_NORMALIZATION, "training_protocol": "freeze3",
            "model_state_dict": model.state_dict(), "calibration": calibration,
            "before_calibration": validation,
        }, final_path)
        tqdm.write(f"Calibrated ResNet18 checkpoint: {final_path}")
        if not args.skip_test:
            result = _verify_resnet(final_path, val, args.batch_size, device)
            (run_dir / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            tqdm.write(
                f"[Epoch {args.epochs}] Before calibration {validation['accuracy']:.2%}. "
                f"Final accuracy {result['test_accuracy']:.2%} "
                f"({result['test_correct']}/{len(val)}), "
                f"balanced accuracy {result['balanced_accuracy']:.2%}."
            )
    elif not args.skip_test and best_validation is not None:
        tqdm.write(
            f"[Best validation, epoch {best_epoch}] {len(val)} samples from the official test split. "
            f"Accuracy {best_validation['accuracy']:.4f}, "
            f"balanced accuracy {best_validation['balanced_accuracy']:.4f}, "
            f"loss {best_validation['loss']:.4f}."
        )
    return run_dir


# =============================================================================
# 6. 程序入口：直接运行本文件时开始训练，被导入时不自动启动训练
# =============================================================================
if __name__ == "__main__":
    torch.set_num_threads(2)
    run_training()
