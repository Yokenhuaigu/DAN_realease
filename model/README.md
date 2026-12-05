# 训练初始化权重

从本仓库的 [训练权重 Release](https://github.com/Yokenhuaigu/DAN_realease/releases/tag/training-weights-v1) 下载所需文件，保留原文件名并放入 `model/`。网页演示的下载步骤见 [演示权重](../weights/README.md)。

## ImageNet 初始化

下载 [resnet18-baseline.pth（44.7 MiB）](https://github.com/Yokenhuaigu/DAN_realease/releases/download/training-weights-v1/resnet18-baseline.pth)，保存到 `model/resnet18-baseline.pth`。供 ResNet18 基线和 DAN `--matched-baseline` 使用，来源为 TorchVision 的 ImageNet-1K V1 权重。[TorchVision 权重说明](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)

## MS-Celeb 初始化

下载 [resnet18_dan.pth（173.1 MiB）](https://github.com/Yokenhuaigu/DAN_realease/releases/download/training-weights-v1/resnet18_dan.pth)，保存到 `model/resnet18_dan.pth`。供 DAN 原配方使用，来源为原作者提供的 MS-Celeb 主干权重。[DAN 作者说明](https://github.com/yaoing/DAN#preparation)

## 校验

从项目根目录运行对应的命令，将结果与表中的 SHA-256 对照。

```powershell
Get-FileHash -Algorithm SHA256 -LiteralPath .\model\resnet18-baseline.pth
Get-FileHash -Algorithm SHA256 -LiteralPath .\model\resnet18_dan.pth
```

| 文件 | SHA-256 |
| --- | --- |
| `resnet18-baseline.pth` | `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec` |
| `resnet18_dan.pth` | `734341508e3ddbcd181e40da0173cf2c77cd0de3bc2455715cc1b7f42a63a6f6` |

如果校验值不同，请重新下载对应的 Release 附件。权重的使用和再分发遵循上游说明。准备好权重后，参见 [实验运行指南](../docs/experiments.md)。

