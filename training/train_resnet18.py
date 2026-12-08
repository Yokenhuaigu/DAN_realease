# =============================================================================
# ResNet18 在 RAF-DB 数据集上的训练入口
# =============================================================================
# 本文件包含数据读取、网络定义、训练、验证、checkpoint 保存和最终测试。
# 网络主体由 torchvision 提供，本文件保留其特征提取部分，并新建七分类层。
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
from hashlib import sha256
from pathlib import Path
import random
from tempfile import NamedTemporaryFile, mkdtemp

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.utils.data as data
from tqdm import tqdm
from torchvision import transforms, models

from gpu_runtime import CudaUnavailable, require_cuda


# =============================================================================
# 2. 全局设置
# =============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent
RAF_PATH = PROJECT_ROOT / "datasets" / "raf-basic"
IMAGENET_WEIGHTS = PROJECT_ROOT / "model" / "resnet18-baseline.pth"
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
        if phase not in ("train", "test"):
            raise ValueError("RAF-DB phase must be 'train' or 'test'.")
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
        if self.data.empty:
            raise ValueError(f"No RAF-DB {phase} samples under {self.raf_path}.")
        if not self.data['label'].isin(range(1, len(LABELS) + 1)).all():
            raise ValueError(f"Invalid RAF-DB {phase} labels under {self.raf_path}.")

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
# 5. ResNet18：特征提取主干 + 全局平均池化 + 分类层
# =============================================================================
class ResNet18(nn.Module):
    # num_class：输出类别数量；pretrained：是否加载本地 ImageNet 预训练权重。
    def __init__(self, num_class=7, pretrained=True):
        super(ResNet18, self).__init__()

        # ---- 5.1 创建 torchvision ResNet18 ----
        # 先创建随机初始化的网络，预训练权重在下方从本地文件加载。
        # 残差块及其快捷连接由 torchvision 的 ResNet18 实现负责构建。
        resnet = models.resnet18(weights=None)

        if pretrained:
            # 按本文件所在目录定位权重，避免工作目录改变导致找不到文件。
            # ImageNet 文件直接保存 state_dict，不需要再取 checkpoint['state_dict']。
            # 先在 CPU 上加载，训练入口随后统一将模型移到选定设备。
            state_dict = torch.load(IMAGENET_WEIGHTS, map_location='cpu', weights_only=True)
            resnet.load_state_dict(state_dict, strict=True)

        # ---- 5.2 保留主干，去掉原模型末尾的平均池化层和分类层 ----
        # 对于 224 x 224 输入，主干内部的主要尺寸变化如下：
        #   输入图片                    [B,   3, 224, 224]
        #   初始卷积、BN、ReLU、最大池化   [B,  64,  56,  56]
        #   layer1                     [B,  64,  56,  56]
        #   layer2                     [B, 128,  28,  28]
        #   layer3                     [B, 256,  14,  14]
        #   layer4                     [B, 512,   7,   7]
        self.features = nn.Sequential(*list(resnet.children())[:-2])

        # ---- 5.3 新建池化与分类层 ----
        # GAP 将每个通道的空间位置取平均，输出 [B, 512, 1, 1]。
        self.gap = nn.AdaptiveAvgPool2d(1)

        # 将展平后的 512 维特征映射到 C 类分数；该分类层是新建的参数。
        self.fc = nn.Linear(512, num_class)

    def forward(self, x):
        # 第一步：通过主干提取特征图，[B, 3, 224, 224] -> [B, 512, 7, 7]。
        x = self.features(x)

        # 第二步：全局平均池化并展平，保留 batch 维度，得到 [B, 512]。
        feat = self.gap(x).view(x.size(0), -1)

        # 第三步：输出 [B, C] 分类分数，直接交给 CrossEntropyLoss。
        # 此处没有转换成类别概率；预测时直接选择得分最高的类别。
        out = self.fc(feat)

        return out


# =============================================================================
# 6. 训练数据、指标与 checkpoint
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
    classes = set(train.label)
    if set(train.label[train_indices]) != classes or set(train.label[val_indices]) != classes:
        raise ValueError("The validation fraction must leave samples of each class in both splits.")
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


def split_fingerprint(train, val):
    digest = sha256()
    for subset in (train, val):
        for index in subset.indices:
            name = subset.dataset.file_paths[index].name
            label = subset.dataset.label[index]
            digest.update(f"{name} {label}\n".encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def checkpoint_metadata(args, train, val, model_name):
    return {
        "format_version": 1,
        "model": model_name,
        "loss": "CrossEntropyLoss",
        "initialization": "ImageNet",
        "labels": LABELS,
        "normalization": {"mean": RGB_MEAN, "std": RGB_STD},
        "training_args": {
            name: str(value) if isinstance(value, Path) else value
            for name, value in vars(args).items()
        },
        "split_sha256": split_fingerprint(train, val),
    }


def save_checkpoint(state, path):
    # 在同一目录写完临时文件后再替换，避免中断时留下半个 checkpoint。
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temp_path = Path(file.name)
    try:
        torch.save(state, temp_path)
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def best_checkpoint(state):
    return {key: value for key, value in state.items()
            if key not in ("optimizer_state_dict", "scheduler_state_dict")}


def load_resume(path, metadata):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("format_version") != metadata["format_version"] or "optimizer_state_dict" not in state:
        raise ValueError("Resume requires last.pth from a run of this training script.")
    for key in ("model", "loss", "initialization", "labels", "normalization", "split_sha256"):
        if state.get(key) != metadata[key]:
            raise ValueError(f"Resume checkpoint does not match {key}.")
    for name in ("seed", "val_fraction", "batch_size", "workers", "lr", "num_head"):
        if state["training_args"].get(name) != metadata["training_args"].get(name):
            raise ValueError(f"Resume checkpoint does not match the training argument {name}.")
    if state["iter"] == state["best_epoch"]:
        # last.pth 已原子写入时，即使进程尚未更新 best.pth，也可以恢复本轮最佳权重。
        selected = best_checkpoint(state)
    else:
        selected = torch.load(path.with_name("best.pth"), map_location="cpu", weights_only=True)
        if (selected["iter"] != state["best_epoch"]
                or selected["validation"] != state["best_validation"]
                or selected["split_sha256"] != metadata["split_sha256"]):
            raise ValueError("The sibling best.pth does not match this resume checkpoint.")
    return state, selected


def run_training(args=None, *, model_factory=None, model_name="ResNet18"):
    args = parse_args() if args is None else args
    if not 0 <= args.seed < 2 ** 32:
        raise ValueError("--seed must be an integer between 0 and 2**32 - 1.")
    if not 0 < args.val_fraction < 1:
        raise ValueError("--val-fraction must be between 0 and 1.")
    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0:
        raise ValueError("--epochs and --batch_size must be positive and --workers must be nonnegative.")
    if not np.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("--lr must be positive and finite.")

    device = require_cuda()
    seed_training(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    train, val = training_datasets(args.raf_path, args.val_fraction, args.seed)
    metadata = checkpoint_metadata(args, train, val, model_name)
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
        resumed, previous_best = load_resume(Path(args.resume), metadata)
        start_epoch = resumed["iter"] + 1
        if start_epoch > args.epochs:
            raise ValueError("--epochs must exceed the epoch stored in the resume checkpoint.")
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
        save_checkpoint(previous_best, best_path)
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
            **metadata,
            "iter": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "validation": validation,
            "best_epoch": best_epoch,
            "best_validation": best_validation,
        }
        save_checkpoint(state, last_path)
        if improved:
            save_checkpoint(best_checkpoint(state), best_path)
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
# 7. 程序入口：直接运行本文件时开始训练，被导入时不自动启动训练
# =============================================================================
if __name__ == "__main__":
    try:
        run_training()
    except CudaUnavailable as error:
        raise SystemExit(str(error)) from error
