"""A3 消融模型：4 头完整交叉注意力 SA+CA（不含 PartitionLoss）。"""

from torch import nn

from networks.dan import DAN


def build_model(num_class: int = 7, pretrained: bool = True) -> nn.Module:
    return DAN(num_class=num_class, num_head=4, pretrained=pretrained, weights_source="msceleb")
