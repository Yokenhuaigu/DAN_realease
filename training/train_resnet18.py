# =============================================================================
# ResNet18 在 RAF-DB 数据集上的训练入口
# =============================================================================
# 职责分工：
#   networks/resnet18.py：定义 ResNet18 主干、全局平均池化和七分类层。
#   本文件：负责数据读取、训练、验证、checkpoint 保存和最终测试。
#
# 整体数据流：
#   对齐后的人脸图片 -> 数据预处理 -> ResNet18 主干
#                  -> 全局平均池化 -> 全连接分类层 -> 七类表情分数
#
# 整体训练流程：
#   解析参数 -> 创建模型 -> 构建 DataLoader -> 配置损失与优化器
#            -> 每轮训练、验证 -> 选择最佳验证结果 -> 最终评估官方测试集
#
# 下文尺寸约定：B 为当前 batch 的样本数量，C 为类别数量，默认为 7。

# =============================================================================
# 1. 依赖导入
# =============================================================================
import argparse
from copy import copy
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
LABELS = ("surprise", "fear", "disgust", "happiness", "sadness", "anger", "neutral")
RGB_MEAN = (0.485, 0.456, 0.406)
RGB_STD = (0.229, 0.224, 0.225)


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
    parser.add_argument('--seed', type=int, default=42, help='Seed for the split and training.')
    parser.add_argument('--val-fraction', type=float, default=0.2,
                        help='Stratified validation fraction of the official training set.')
    parser.add_argument('--checkpoint-dir', type=Path, default=checkpoint_dir,
                        help='Parent directory for a new run.')
    parser.add_argument('--resume', type=Path, help="Resume from a previous run's last.pth.")
    parser.add_argument('--skip-test', action='store_true',
                        help='Defer final test evaluation, for example before a planned resume.')

# =============================================================================
# 4. RafDataSet：读取表情标签，定位图片，并返回单个样本
# =============================================================================
class RafDataSet(data.Dataset):
    # phase 表示 RAF-DB 的官方划分。验证集由官方训练集再切分。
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


def training_datasets(raf_path, val_fraction, seed):
    from sklearn.model_selection import train_test_split

    train_transform = transforms.Compose([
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
    train = RafDataSet(raf_path, phase="train", transform=train_transform)
    val = copy(train)
    val.transform = evaluation_transform()
    train_indices, val_indices = train_test_split(
        list(range(len(train))), test_size=val_fraction, random_state=seed, stratify=train.label,
    )
    return data.Subset(train, train_indices), data.Subset(val, val_indices)


def seed_training(seed):
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)


def seed_data_worker(_worker_id):
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    correct = 0
    samples = 0
    observed = []
    predicted = []
    with torch.set_grad_enabled(training):
        for images, targets in loader:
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


def best_checkpoint(state):
    return {key: value for key, value in state.items()
            if key not in ("optimizer_state_dict", "scheduler_state_dict")}


def load_resume(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    selected = best_checkpoint(state) if state["iter"] == state["best_epoch"] else torch.load(
        path.with_name("best.pth"), map_location="cpu", weights_only=True
    )
    return state, selected


def run_training(args=None, *, model_factory=None, model_name="ResNet18"):
    args = parse_args() if args is None else args

    device = require_cuda()
    seed_training(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    train, val = training_datasets(args.raf_path, args.val_fraction, args.seed)
    tqdm.write(f"Training size: {len(train)}. Validation size: {len(val)}. Seed: {args.seed}.")
    loader_options = {
        "batch_size": args.batch_size,
        "num_workers": args.workers,
        "pin_memory": True,
        "worker_init_fn": seed_data_worker,
    }
    train_generator = torch.Generator()
    train_loader = data.DataLoader(train, shuffle=True, generator=train_generator, **loader_options)
    val_loader = data.DataLoader(val, generator=torch.Generator().manual_seed(args.seed), **loader_options)

    model_factory = ResNet18 if model_factory is None else model_factory
    model = model_factory(num_class=len(LABELS), pretrained=args.resume is None).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, weight_decay=1e-4, momentum=0.9)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

    start_epoch = 1
    previous_best = None
    best_validation = None
    if args.resume is not None:
        resumed, previous_best = load_resume(Path(args.resume))
        start_epoch = resumed["iter"] + 1
        model.load_state_dict(resumed["model_state_dict"], strict=True)
        optimizer.load_state_dict(resumed["optimizer_state_dict"])
        scheduler.load_state_dict(resumed["scheduler_state_dict"])
        best_epoch, best_validation = resumed["best_epoch"], resumed["best_validation"]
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

    for epoch in tqdm(range(start_epoch, args.epochs + 1)):
        # 按轮次设置随机流，使从 last.pth 开始的下一轮与连续运行一致。
        epoch_seed = args.seed + epoch
        seed_training(epoch_seed)
        train_generator.manual_seed(epoch_seed)
        learning_rate = optimizer.param_groups[0]["lr"]
        trained = run_epoch(model, train_loader, criterion, device, optimizer)
        validation = run_epoch(model, val_loader, criterion, device)
        scheduler.step()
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
            "validation": validation,
            "best_epoch": best_epoch,
            "best_validation": best_validation,
        }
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

    if not args.skip_test:
        # 选模结束后才创建和评估官方测试集。
        selected = torch.load(best_path, map_location="cpu", weights_only=True)
        model.load_state_dict(selected["model_state_dict"], strict=True)
        test = RafDataSet(args.raf_path, phase="test", transform=evaluation_transform())
        test_loader = data.DataLoader(test, generator=torch.Generator().manual_seed(args.seed), **loader_options)
        result = run_epoch(model, test_loader, criterion, device)
        tqdm.write(
            f"[Test, epoch {best_epoch}] {len(test)} samples. Accuracy {result['accuracy']:.4f}, "
            f"balanced accuracy {result['balanced_accuracy']:.4f}, loss {result['loss']:.4f}."
        )
    return run_dir


# =============================================================================
# 6. 程序入口：直接运行本文件时开始训练，被导入时不自动启动训练
# =============================================================================
if __name__ == "__main__":
    run_training()
