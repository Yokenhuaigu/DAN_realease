"""A1 消融模型：4 头仅保留空间注意力 SpatialAttention（移除 ChannelAttention）。"""

import torch
from torch import nn
from torch.nn import functional as F

from ablation.common import init_head_weights, load_msceleb_backbone
from networks.dan import SpatialAttention


class SpatialOnlyHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.sa = SpatialAttention()
        self.gap = nn.AdaptiveAvgPool2d(1)
        init_head_weights(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sa = self.sa(x)
        return self.gap(sa).view(sa.size(0), -1)


class SpatialOnlyDAN(nn.Module):
    def __init__(self, num_class: int = 7, num_head: int = 4, pretrained: bool = True):
        super().__init__()
        self.features = load_msceleb_backbone(pretrained=pretrained)
        self.num_head = num_head
        for i in range(num_head):
            setattr(self, f"cat_head{i}", SpatialOnlyHead())
        self.fc = nn.Linear(512, num_class)
        self.bn = nn.BatchNorm1d(num_class)

    def forward(self, x: torch.Tensor):
        feat_map = self.features(x)
        heads = [getattr(self, f"cat_head{i}")(feat_map) for i in range(self.num_head)]
        heads = torch.stack(heads).permute(1, 0, 2)
        heads = F.log_softmax(heads, dim=1)
        logits = self.bn(self.fc(heads.sum(dim=1)))
        return logits, feat_map, heads


def build_model(num_class: int = 7, pretrained: bool = True) -> nn.Module:
    return SpatialOnlyDAN(num_class=num_class, num_head=4, pretrained=pretrained)
