# =============================================================================
# ResNet18 网络：特征提取主干 + 全局平均池化 + 七分类层
# =============================================================================
# 本文件负责定义 ResNet18 分类网络；数据读取、训练和评估流程位于 training/train_resnet18.py。
#
# 整体数据流：
#   对齐后的人脸图片 -> ResNet18 主干 -> 全局平均池化 -> 全连接分类层 -> 七类表情分数
#
# 下文尺寸约定：B 为当前 batch 的样本数量，C 为类别数量，默认为 7。

from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models


PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGENET_WEIGHTS = PROJECT_ROOT / "model" / "resnet18-baseline.pth"


class ResNet18(nn.Module):
    # num_class：输出类别数量；pretrained：是否加载本地 ImageNet 预训练权重。
    def __init__(self, num_class=7, pretrained=True):
        super(ResNet18, self).__init__()

        # ---- 1. 创建 torchvision ResNet18 ----
        # 先创建随机初始化的网络，预训练权重在下方从本地文件加载。
        # 残差块及其快捷连接由 torchvision 的 ResNet18 实现负责构建。
        resnet = models.resnet18(weights=None)

        if pretrained:
            # 按项目根目录定位权重，避免工作目录改变导致找不到文件。
            # ImageNet 文件直接保存 state_dict，不需要再取 checkpoint['state_dict']。
            # 先在 CPU 上加载，训练入口随后统一将模型移到选定设备。
            state_dict = torch.load(IMAGENET_WEIGHTS, map_location="cpu", weights_only=True)
            resnet.load_state_dict(state_dict, strict=True)

        # ---- 2. 保留主干，去掉原模型末尾的平均池化层和分类层 ----
        # 对于 224 x 224 输入，主干内部的主要尺寸变化如下：
        #   输入图片                    [B,   3, 224, 224]
        #   初始卷积、BN、ReLU、最大池化   [B,  64,  56,  56]
        #   layer1                     [B,  64,  56,  56]
        #   layer2                     [B, 128,  28,  28]
        #   layer3                     [B, 256,  14,  14]
        #   layer4                     [B, 512,   7,   7]
        self.features = nn.Sequential(*list(resnet.children())[:-2])

        # ---- 3. 新建池化与分类层 ----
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
