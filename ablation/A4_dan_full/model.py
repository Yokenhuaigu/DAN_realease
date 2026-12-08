"""A4 完整模型：4 头完整 DAN（SA+CA + AffinityLoss + PartitionLoss）。"""

from torch import nn

from networks.dan import DAN


def build_model(num_class: int = 7, pretrained: bool = True) -> nn.Module:
    return DAN(num_class=num_class, num_head=4, pretrained=pretrained, weights_source="msceleb")
