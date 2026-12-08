"""B3 消融模型：八头 DAN（K=8，MS-Celeb 预训练）。"""

from torch import nn

from networks.dan import DAN


def build_model(num_class: int = 7, pretrained: bool = True) -> nn.Module:
    return DAN(num_class=num_class, num_head=8, pretrained=pretrained, weights_source="msceleb")
