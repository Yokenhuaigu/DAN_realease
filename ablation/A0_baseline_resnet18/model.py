"""A0 基线模型：加载 model/resnet18-baseline.pth 的 ResNet18（无注意力头、仅 GAP + FC）。"""

import torch
from torch import nn

from networks.resnet18 import ResNet18


class BaselineResNet18(ResNet18):
    def forward(self, x: torch.Tensor):
        feat_map = self.features(x)
        pooled = self.gap(feat_map).view(feat_map.size(0), -1)
        logits = self.fc(pooled)
        return logits, feat_map, None


def build_model(num_class: int = 7, pretrained: bool = True) -> nn.Module:
    return BaselineResNet18(num_class=num_class, pretrained=pretrained)
