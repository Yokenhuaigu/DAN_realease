# =============================================================================
# DAN 网络：ResNet18 主干 + 多个注意力头 + 表情分类层
# =============================================================================
# 本文件负责定义网络结构；数据读取、损失计算和训练循环位于 training/train_dan.py。
#
# 整体数据流：
#   图片 -> ResNet18 主干 -> 多个并行的 CrossAttentionHead
#        -> 沿注意力头维度融合 -> 全连接分类层 -> BatchNorm
#
# 每个注意力头内部的数据流：
#   主干特征图 -> SpatialAttention -> ChannelAttention -> 512 维特征向量
#
# 下文尺寸约定：
#   B：一个 batch 中的图片数量；K：注意力头数量；C：分类数量。
#   h、w：主干输出特征图的高、宽，输入为 224 x 224 时通常为 7 x 7。

from pathlib import Path

from torch import nn
from torch.nn import functional as F
import torch
import torch.nn.init as init
from torchvision import models


# =============================================================================
# 1. DAN：组装主干、注意力头和分类层
# =============================================================================
class DAN(nn.Module):
    # num_class：分类数量，RAF-DB 默认分为 7 类表情。
    # num_head：并行注意力头数量，默认 4 个；各头结构相同、参数独立。
    # pretrained：是否使用预训练的主干权重。
    # weights_source：预训练权重来源，支持 MSCeleb 和 ImageNet。
    # imagenet_path：可选的本地完整 torchvision 权重，用于匹配基准实验。
    def __init__(self, num_class=7, num_head=4, pretrained=True, weights_source='msceleb', imagenet_path=None):
        super(DAN, self).__init__()

        # ---- 1.1 创建 ResNet18，并按配置加载主干的预训练权重 ----
        if weights_source not in ('msceleb', 'imagenet'):
            raise ValueError(f'Unknown weights_source: {weights_source}')

        # ImageNet 模式优先使用实验指定的本地权重，否则由 torchvision 加载。
        weights = (models.ResNet18_Weights.IMAGENET1K_V1
                   if pretrained and weights_source == 'imagenet' and imagenet_path is None else None)
        resnet = models.resnet18(weights=weights)

        if pretrained and weights_source == 'imagenet' and imagenet_path is not None:
            state_dict = torch.load(imagenet_path, map_location='cpu', weights_only=True)
            resnet.load_state_dict(state_dict, strict=True)

        # MSCeleb 模式从本地 checkpoint 加载权重。
        # 以项目目录为基准定位预训练权重。
        # strict=True 要求 checkpoint 的参数名称及形状与 resnet 完整匹配。
        if pretrained and weights_source == 'msceleb':
            path = Path(__file__).resolve().parents[1] / "model" / "resnet18_dan.pth"
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            resnet.load_state_dict(checkpoint['state_dict'], strict=True)

        # ---- 1.2 保留特征提取主干 ----
        # 去掉原始 ResNet18 最后的平均池化层和分类全连接层。
        # 保留空间维度，供后面的注意力模块使用，而不是直接得到分类结果。
        # 例如：[B, 3, 224, 224] -> [B, 512, 7, 7]。
        self.features = nn.Sequential(*list(resnet.children())[:-2])

        # ---- 1.3 创建 K 个独立的注意力头 ----
        # setattr 会把各头注册为模型子模块，名称为 cat_head0、cat_head1 等。
        # 因此它们的参数能够被优化器获取，也会进入模型的 state_dict。
        self.num_head = num_head
        for i in range(num_head):
            setattr(self, "cat_head%d" % i, CrossAttentionHead())

        # ---- 1.4 创建最终分类层 ----
        # 融合后的 512 维特征映射到 C 个类别，再对分类分数做 BatchNorm。
        self.fc = nn.Linear(512, num_class)
        self.bn = nn.BatchNorm1d(num_class)

    def forward(self, x):
        # 第一步：提取主干特征图 x，形状为 [B, 512, h, w]。
        x = self.features(x)

        # 第二步：各注意力头分别处理同一份主干特征图。
        # 每个头返回 [B, 512]；heads 暂时是包含 K 个张量的 Python 列表。
        heads = []
        for i in range(self.num_head):
            heads.append(getattr(self, "cat_head%d" % i)(x))

        # stack 默认在最前面增加一个维度：[K, B, 512]。
        # permute 调整维度顺序，得到 [B, K, 512]，方便沿头的维度进行处理。
        heads = torch.stack(heads).permute([1, 0, 2])

        # 第三步：有多个头时，对每个样本、每个特征维度，在 K 个头之间
        # 执行 log_softmax。dim=1 指注意力头维度，不是表情类别维度。
        # 此后 heads 保存的是处理后的对数值；只有一个头时跳过这一步。
        if heads.size(1) > 1:
            heads = F.log_softmax(heads, dim=1)

        # 第四步：沿注意力头维度求和，将 [B, K, 512] 融合为 [B, 512]。
        # 再经过 FC 和 BatchNorm，得到 [B, C] 的分类分数。
        out = self.fc(heads.sum(dim=1))
        out = self.bn(out)

        # 三个返回值分别供训练脚本中的三种损失使用：
        #   out   -> 交叉熵分类损失；这是分类分数，尚未转成类别概率。
        #   x     -> AffinityLoss，使用注意力处理前的主干特征图。
        #   heads -> PartitionLoss，使用上述处理后的各头特征。
        return out, x, heads


# =============================================================================
# 2. CrossAttentionHead：单个注意力头，先处理空间，再处理通道
# =============================================================================
class CrossAttentionHead(nn.Module):
    def __init__(self):
        super().__init__()

        # SA 保持特征图尺寸，CA 将其池化并输出一个 512 维向量。
        self.sa = SpatialAttention()
        self.ca = ChannelAttention()

        # 只初始化当前注意力头内部的模块，不会重新初始化 ResNet18 主干。
        self.init_weights()

    def init_weights(self):
        # 遍历本注意力头及其所有子模块，按层类型设置初始参数。
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                # 卷积层：Kaiming 正态初始化；存在偏置时将偏置设为 0。
                init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                # 二维 BatchNorm：缩放参数设为 1，平移参数设为 0。
                init.constant_(m.weight, 1)
                init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                # 全连接层：使用标准差为 0.001 的零均值正态分布初始化。
                init.normal_(m.weight, std=0.001)
                if m.bias is not None:
                    init.constant_(m.bias, 0)

    def forward(self, x):
        # 空间注意力：[B, 512, h, w] -> [B, 512, h, w]。
        sa = self.sa(x)

        # 通道注意力：[B, 512, h, w] -> [B, 512]。
        ca = self.ca(sa)

        return ca


# =============================================================================
# 3. SpatialAttention：生成空间权重，对不同位置的特征进行加权
# =============================================================================
class SpatialAttention(nn.Module):
    def __init__(self):
        super().__init__()

        # 先用 1 x 1 卷积将通道数从 512 降到 256，保持空间尺寸不变。
        self.conv1x1 = nn.Sequential(
            nn.Conv2d(512, 256, kernel_size=1),
            nn.BatchNorm2d(256),
        )

        # 三条并行卷积分支：分别使用方形、横向和纵向卷积核。
        # 各分支均将通道数恢复到 512，并通过 padding 保持空间尺寸一致，
        # 因此后面可以直接将三个分支的结果逐元素相加。
        self.conv_3x3 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
        )
        self.conv_1x3 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=(1, 3), padding=(0, 1)),
            nn.BatchNorm2d(512),
        )
        self.conv_3x1 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=(3, 1), padding=(1, 0)),
            nn.BatchNorm2d(512),
        )
        self.relu = nn.ReLU()

    def forward(self, x):
        # 第一步：降维，得到 [B, 256, h, w]。
        y = self.conv1x1(x)

        # 第二步：融合三个卷积分支，再经过 ReLU，得到 [B, 512, h, w]。
        y = self.relu(self.conv_3x3(y) + self.conv_1x3(y) + self.conv_3x1(y))

        # 第三步：沿通道维度求和，生成 [B, 1, h, w] 的空间权重图。
        # keepdim=True 保留通道维度，便于后续乘法中的广播。
        # 这里没有 sigmoid 或 softmax，空间权重不要求落在 0 到 1 之间。
        y = y.sum(dim=1, keepdim=True)

        # 第四步：将同一张空间权重图广播到 512 个通道，与原始 x 相乘。
        # 输出仍是 [B, 512, h, w]，各空间位置的特征强度经过了加权。
        out = x * y
        return out


# =============================================================================
# 4. ChannelAttention：生成通道权重，输出加权后的特征向量
# =============================================================================
class ChannelAttention(nn.Module):
    def __init__(self):
        super().__init__()

        # 全局平均池化：对每个通道的空间位置取平均，将 h x w 压缩成 1 x 1。
        self.gap = nn.AdaptiveAvgPool2d(1)

        # 通过一个先压缩、再扩展的全连接网络，学习 512 个通道各自的权重。
        # 维度变化：512 -> 32 -> 512；最后的 Sigmoid 将权重限制在 0 到 1。
        self.attention = nn.Sequential(
            nn.Linear(512, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 512),
            nn.Sigmoid()
        )

    def forward(self, sa):
        # 输入 sa 是已经经过空间注意力加权的特征图。
        # 池化：[B, 512, h, w] -> [B, 512, 1, 1]。
        sa = self.gap(sa)

        # 展平：[B, 512, 1, 1] -> [B, 512]，保留 batch 维度。
        sa = sa.view(sa.size(0), -1)

        # 为每个样本生成 512 个通道权重，y 的形状为 [B, 512]。
        y = self.attention(sa)

        # 对池化后的特征向量逐通道加权，输出 [B, 512]。
        # 因此一个注意力头最终返回向量，而不是带空间维度的特征图。
        out = sa * y

        return out
