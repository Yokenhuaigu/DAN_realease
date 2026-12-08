# =============================================================================
# DAN 在 RAF-DB 数据集上的训练入口
# =============================================================================
# 职责分工：
#   networks/dan.py：定义 ResNet18 主干、注意力头和分类层。
#   本文件：读取数据、配置损失与优化器、执行训练和验证、保存模型。
#
# 整体流程：
#   解析参数 -> 创建模型 -> 构建数据集与 DataLoader
#            -> 配置损失和学习率 -> 逐轮训练、验证 -> 按条件保存 checkpoint
#
# 下文尺寸约定：
#   B：当前 batch 的样本数；K：注意力头数量；C：表情类别数，默认为 7。
#   输入图片为 [B, 3, 224, 224]，主干特征图为 [B, 512, 7, 7]。

# =============================================================================
# 1. 依赖导入
# =============================================================================
import os
from pathlib import Path
import sys
from functools import partial
from tqdm import tqdm
import argparse

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PIL import Image
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.utils.data as data
from torchvision import transforms
from sklearn.metrics import balanced_accuracy_score

from networks.dan import DAN
from training import train_resnet18 as baseline_training
from utils.gpu_runtime import CudaUnavailable, require_cuda


# =============================================================================
# 2. 全局设置
# =============================================================================
# PartitionLoss 分母中使用的小量，避免方差为 0 时直接除以 0。
eps = sys.float_info.epsilon


# =============================================================================
# 3. 命令行参数：控制数据路径、batch 大小和训练配置
# =============================================================================
def parse_args():
    parser = argparse.ArgumentParser()

    # 数据集根目录：下方的数据读取代码会继续拼接标签文件和图片目录。
    parser.add_argument(
        '--raf_path', type=str, help='RAF-DB dataset path.'
    )

    # batch_size：每个 batch 的图片数量；workers：数据加载的子进程数。
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size.')

    # 原有协议对注意力头使用 5 倍学习率；匹配协议中全部参数使用同一个学习率。
    parser.add_argument(
        '--lr', type=float, help='Initial SGD learning rate (0.01 legacy, 0.0125 matched).'
    )
    parser.add_argument(
        '--workers', default=2, type=int, help='Number of data loading workers.'
    )

    # epochs：完整遍历训练集的轮数；num_head：模型内部并行注意力头数量。
    parser.add_argument('--epochs', type=int, default=40, help='Total training epochs.')
    parser.add_argument('--num_head', type=int, default=4, help='Number of attention heads.')
    parser.add_argument('--matched-baseline', action='store_true',
                        help='Compare architectures using the ResNet18 ImageNet and cross-entropy protocol.')
    matched_options = parser.add_argument_group('options for --matched-baseline')
    baseline_training.add_protocol_arguments(
        matched_options, baseline_training.PROJECT_ROOT / 'checkpoints' / 'dan_matched_runs',
    )

    args = parser.parse_args()
    if not args.matched_baseline and (args.resume is not None or args.skip_test):
        parser.error('--resume and --skip-test require --matched-baseline.')
    if args.raf_path is None:
        args.raf_path = baseline_training.RAF_PATH
    if args.lr is None:
        args.lr = baseline_training.DEFAULT_LR if args.matched_baseline else 0.01
    return args


# =============================================================================
# 4. RafDataSet：读取标签、定位对齐后的人脸图片、返回单个样本
# =============================================================================
class RafDataSet(data.Dataset):
    # phase='train' 时读取训练样本，其他值走 test 样本分支。
    # transform 决定读取图片后执行哪些预处理或数据增强操作。
    def __init__(self, raf_path, phase, transform=None):
        self.transform = transform
        self.raf_path = raf_path

        # 标签文件每行包含图片文件名和表情编号，以空格分隔，没有表头。
        df = pd.read_csv(
            os.path.join(self.raf_path, 'EmoLabel/list_patition_label.txt'),
            sep=' ', header=None, names=['name', 'label']
        )

        # 通过文件名前缀筛选 train/test，而不是在这里重新随机划分数据。
        if phase == 'train':
            self.data = df[df['name'].str.startswith('train')]
        else:
            self.data = df[df['name'].str.startswith('test')]

        file_names = self.data.loc[:, 'name'].values

        # 原始标签编号为 1~7；减 1 后得到交叉熵需要的类别索引 0~6。
        self.label = self.data.loc[:, 'label'].values - 1

        # 标签文件使用原始文件名，实际读取的是 Image/aligned 下的对齐图片。
        # 例如：train_00001.jpg -> train_00001_aligned.jpg。
        self.file_paths = []
        for f in file_names:
            f = f.split(".")[0] + "_aligned.jpg"
            path = os.path.join(self.raf_path, 'Image/aligned', f)
            self.file_paths.append(path)

    def __len__(self):
        # DataLoader 用这个长度确定数据集的样本数量。
        return len(self.file_paths)

    def __getitem__(self, idx):
        # 根据索引读取一张图片，并统一为 RGB 三通道。
        path = self.file_paths[idx]
        image = Image.open(path).convert('RGB')
        label = self.label[idx]

        # 训练和验证传入不同的 transform，复用同一套图片读取逻辑。
        if self.transform is not None:
            image = self.transform(image)

        # 使用本文件的预处理后，image 为 [3, 224, 224]，label 为单个类别索引。
        return image, label


# =============================================================================
# 5. 辅助损失函数
# =============================================================================
# 5.1 AffinityLoss：约束主干特征靠近其真实类别的可学习中心
class AffinityLoss(nn.Module):
    def __init__(self, device, num_class=7, feat_dim=512):
        super(AffinityLoss, self).__init__()
        self.num_class = num_class
        self.feat_dim = feat_dim
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.device = device

        # 每个类别对应一个 512 维中心，形状为 [C, 512]。
        # nn.Parameter 使中心可以学习；下方优化器会显式加入这些参数。
        self.centers = nn.Parameter(torch.randn(self.num_class, self.feat_dim).to(device))

    def forward(self, x, labels):
        # 输入来自 DAN 返回的主干特征图，而不是注意力头的输出。
        # GAP 并展平：[B, 512, 7, 7] -> [B, 512]。
        x = self.gap(x).view(x.size(0), -1)

        batch_size = x.size(0)

        # 计算每个样本到每个类别中心的平方欧氏距离，得到 [B, C]。
        # 公式：||x_i - c_j||² = ||x_i||² + ||c_j||² - 2 * x_i·c_j。
        # 前两项先广播相加，再通过 addmm_ 原地加入矩阵乘法项。
        distmat = torch.pow(x, 2).sum(dim=1, keepdim=True).expand(batch_size, self.num_class) + \
                  torch.pow(self.centers, 2).sum(dim=1, keepdim=True).expand(self.num_class, batch_size).t()
        distmat.addmm_(x, self.centers.t(), beta=1, alpha=-2)

        # 构造 [B, C] 布尔掩码：每一行仅真实类别对应的位置为 True。
        # 例如标签为 2 的样本，只保留它到第 2 类中心的距离。
        classes = torch.arange(self.num_class).long().to(self.device)
        labels = labels.unsqueeze(1).expand(batch_size, self.num_class)
        mask = labels.eq(classes.expand(batch_size, self.num_class))

        dist = distmat * mask.float()

        # 用类别中心在各特征维度上的方差总和对距离进行归一化。
        dist = dist / self.centers.var(dim=0).sum()

        # 限制数值范围，然后求和并除以当前 batch 的样本数量。
        loss = dist.clamp(min=1e-12, max=1e+12).sum() / batch_size

        return loss


# 5.2 PartitionLoss：通过头间差异约束，鼓励多个注意力头学习不同特征
class PartitionLoss(nn.Module):
    def forward(self, x):
        # 输入是 DAN 返回的 heads，形状为 [B, K, 512]。
        # 多头情况下，它已经在模型内部沿头维度经过 log_softmax。
        num_head = x.size(1)

        if num_head > 1:
            # 先沿 K 个头计算方差，再对所有样本和特征维度取平均。
            var = x.var(dim=1).mean()

            # 头间方差越大，这一项越小；最小化损失可鼓励头间产生差异。
            loss = torch.log(1 + num_head / (var + eps))
        else:
            # 只有一个头时无需约束头间差异，这一项直接为 0。
            loss = 0

        return loss


# =============================================================================
# 6. 训练主流程
# =============================================================================
class MatchedDAN(DAN):
    def __init__(self, num_class, num_head, pretrained):
        super().__init__(
            num_class=num_class, num_head=num_head, pretrained=pretrained,
            weights_source="imagenet", imagenet_path=baseline_training.IMAGENET_WEIGHTS,
        )

    def forward(self, images):
        # 只有单样本训练批次使用 BN1d 的运行统计量，保留相同的样本和批次边界。
        if not self.training or images.size(0) != 1:
            return super().forward(images)[0]
        layers = [layer for layer in self.modules() if isinstance(layer, nn.BatchNorm1d) and layer.training]
        try:
            for layer in layers:
                layer.eval()
            return super().forward(images)[0]
        finally:
            for layer in layers:
                layer.train()


def run_training():
    # ---- 6.1 读取参数，选择计算设备，创建 DAN 模型 ----
    args = parse_args()
    if args.matched_baseline:
        if args.num_head < 1:
            raise ValueError("--num_head must be positive.")
        return baseline_training.run_training(
            args, model_factory=partial(MatchedDAN, num_head=args.num_head), model_name="DAN",
        )
    device = require_cuda()

    # 保留原训练配方的 cuDNN 算法选择与确定性配置。
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.enabled = True

    # 仅显式指定注意力头数量，其余使用 DAN 的默认参数：
    # 7 类分类、启用预训练、使用本地 MSCeleb 权重。
    model = DAN(num_head=args.num_head)
    model.to(device)

    # ---- 6.2 训练集：数据增强、标准化和 batch 加载 ----
    data_transforms = transforms.Compose([
        # 统一输入尺寸，再随机进行水平翻转。
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),

        # 以 0.2 的概率执行下面整组操作：先旋转，再带填充随机裁剪。
        transforms.RandomApply([
            transforms.RandomRotation(20),
            transforms.RandomCrop(224, padding=32)
        ], p=0.2),
        # 将图片转为通道在前的张量，并按 RGB 通道进行标准化。
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
        # 随机擦除部分区域，擦除面积占整张图片的比例范围为 2%~25%。
        transforms.RandomErasing(scale=(0.02, 0.25)),
    ])

    train_dataset = RafDataSet(args.raf_path, phase='train', transform=data_transforms)
    print('Whole train set size:', train_dataset.__len__())

    # shuffle=True：每轮打乱训练样本顺序。
    # pin_memory=True：使用固定内存，以便向 CUDA 设备传输数据。
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch_size, num_workers=args.workers,
        shuffle=True, pin_memory=True
    )

    # ---- 6.3 验证集：使用标签文件中的 test 样本，不进行随机增强 ----
    # 训练、验证使用相同的尺寸和标准化参数。
    data_transforms_val = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    val_dataset = RafDataSet(args.raf_path, phase='test', transform=data_transforms_val)
    print('Validation set size:', val_dataset.__len__())

    # 验证时保持样本顺序，不打乱数据。
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=args.batch_size, num_workers=args.workers,
        shuffle=False, pin_memory=True
    )

    # ---- 6.4 定义三种损失，并统一训练和验证的损失组合 ----
    # 分类损失使用最终分数；AffinityLoss 使用主干特征；PartitionLoss 使用各头特征。
    criterion_cls = torch.nn.CrossEntropyLoss()
    criterion_af = AffinityLoss(device)
    criterion_pt = PartitionLoss()

    def compute_loss(out, feat, heads, targets):
        # 三项损失的权重均为 1，训练与验证共用同一个计算入口。
        return (
            criterion_cls(out, targets)
            + criterion_af(feat, targets)
            + criterion_pt(heads)
        )

    # ---- 6.5 优化器和学习率调度 ----
    # 将参数分成两组：预训练主干，以及注意力头、分类层和可学习类别中心。
    # 第一组使用 args.lr；第二组使用 5 倍学习率。
    # criterion_af 不属于 model，必须在这里单独将其参数加入优化器。
    backbone_params = list(model.features.parameters())
    head_params = [p for n, p in model.named_parameters() if not n.startswith('features.')] + list(criterion_af.parameters())
    optimizer = torch.optim.SGD([
        {'params': backbone_params, 'lr': args.lr},
        {'params': head_params, 'lr': args.lr * 5.0},
    ], lr=args.lr, weight_decay=1e-4, momentum=0.9)
    # 每完成 10 轮，将两组参数的学习率都乘以 0.1。
    # scheduler.step() 位于下方每轮验证结束的位置。
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

    # ---- 6.6 初始化保存目录和最佳准确率，开始逐轮训练 ----
    os.makedirs('checkpoints', exist_ok=True)
    best_acc = 0
    for epoch in tqdm(range(1, args.epochs + 1)):
        # running_loss：各 batch 损失之和；correct_sum：预测正确的样本总数。
        # iter_cnt：本轮已处理的 batch 数量。
        running_loss = 0.0
        correct_sum = 0
        iter_cnt = 0
        # 训练模式下，BatchNorm 使用当前 batch 的统计量并更新运行统计量。
        model.train()

        # ---- 6.7 训练一个 epoch：前向传播 -> 计算损失 -> 反向传播 -> 更新参数 ----
        for (imgs, targets) in train_loader:
            iter_cnt += 1

            # 清除上一个 batch 的梯度，避免梯度在不同 batch 之间累积。
            optimizer.zero_grad()

            # imgs 为 [B, 3, 224, 224]，targets 为 [B]，都移到选定设备。
            imgs = imgs.to(device)
            targets = targets.to(device)

            # DAN 返回：分类分数 [B, 7]、主干特征图 [B, 512, 7, 7]、
            # 各注意力头特征 [B, K, 512]。
            out, feat, heads = model(imgs)
            loss = compute_loss(out, feat, heads, targets)

            # 计算梯度，再更新模型参数及 AffinityLoss 中的类别中心。
            loss.backward()
            optimizer.step()

            # 累计本 batch 的损失和预测正确数。
            # torch.max(out, 1) 在类别维度选取最高分，其索引就是预测类别。
            running_loss += loss.item()
            _, predicts = torch.max(out, 1)
            correct_num = torch.eq(predicts, targets).sum()
            correct_sum += correct_num

        # 训练准确率按样本统计；打印的损失按 batch 数量取平均。
        # 日志中的 LR 来自优化器第一组，即主干参数组。
        acc = correct_sum.float() / float(train_dataset.__len__())
        running_loss = running_loss / iter_cnt
        tqdm.write('[Epoch %d] Training accuracy: %.4f. Loss: %.3f. LR %.6f' % (
            epoch, acc, running_loss, optimizer.param_groups[0]['lr']))

        # ---- 6.8 验证一个 epoch：关闭梯度记录，仅计算损失和指标 ----
        with torch.no_grad():
            # 清空验证统计量；这些数值与上方训练阶段分别累计。
            running_loss = 0.0
            iter_cnt = 0
            bingo_cnt = 0
            sample_cnt = 0
            # 收集各 batch 的真实标签和预测标签，用于计算 balanced accuracy。
            y_true = []
            y_pred = []

            # 评估模式下，BatchNorm 使用已保存的运行统计量。
            # no_grad 负责关闭梯度记录，eval 负责切换模块的训练/评估行为。
            model.eval()
            for (imgs, targets) in val_loader:
                imgs = imgs.to(device)
                targets = targets.to(device)

                # 前向传播与训练保持相同接口，但不进行反向传播或参数更新。
                out, feat, heads = model(imgs)
                loss = compute_loss(out, feat, heads, targets)

                # bingo_cnt 累计正确样本数，sample_cnt 累计已验证的样本数。
                running_loss += loss.item()
                iter_cnt += 1
                _, predicts = torch.max(out, 1)
                correct_num = torch.eq(predicts, targets)
                bingo_cnt += correct_num.sum().cpu()
                sample_cnt += out.size(0)

                # 转到 CPU 的 NumPy 数组，供后面的 sklearn 指标函数使用。
                y_true.append(targets.cpu().numpy())
                y_pred.append(predicts.cpu().numpy())

            # 验证损失按 batch 取平均；完成本轮验证后推进学习率调度器。
            running_loss = running_loss / iter_cnt
            scheduler.step()

            # 普通准确率：预测正确数 / 样本总数。
            # 当前实现先将准确率保留 4 位小数，再更新 best_acc。
            acc = bingo_cnt.float() / float(sample_cnt)
            acc = np.around(acc.numpy(), 4)
            best_acc = max(acc, best_acc)

            # 将所有 batch 的标签拼成一维数组。
            # balanced accuracy 是各类别召回率的平均值，各类别权重相同。
            # best_acc 和保存条件仍使用上面的普通准确率 acc。
            y_true = np.concatenate(y_true)
            y_pred = np.concatenate(y_pred)
            balanced_acc = np.around(balanced_accuracy_score(y_true, y_pred), 4)

            # 输出本轮普通准确率、平衡准确率、平均损失和历史最佳普通准确率。
            tqdm.write("[Epoch %d] Validation accuracy:%.4f. bacc:%.4f. Loss:%.3f" % (
                epoch, acc, balanced_acc, running_loss))
            tqdm.write("best_acc:" + str(best_acc))

            # ---- 6.9 按原有条件保存 checkpoint ----
            # acc 必须严格大于 0.87，并且达到当前最佳值（包含并列最佳）。
            # 保存轮次、模型参数和优化器状态，文件名带有 acc 与 bacc。
            if acc > 0.87 and acc == best_acc:
                torch.save({
                    'iter': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                }, os.path.join('checkpoints', "rafdb_epoch" + str(epoch) + "_acc" + str(acc) + "_bacc" + str(balanced_acc) + ".pth"))
                tqdm.write('Model saved.')


# =============================================================================
# 7. 程序入口：直接运行本文件时启动训练，被其他模块导入时不自动训练
# =============================================================================
if __name__ == "__main__":
    try:
        run_training()
    except CudaUnavailable as error:
        raise SystemExit(str(error)) from error
