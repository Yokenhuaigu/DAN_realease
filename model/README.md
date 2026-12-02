# 训练初始化权重

按要执行的训练准备相应的初始化权重。两份文件分别来自 TorchVision 和 DAN 作者。网页演示的下载步骤见 [演示权重](../weights/README.md)。

| 在项目中的路径 | 用途 | 上游来源 |
| --- | --- | --- |
| `model/resnet18-baseline.pth` | ResNet18 基线与 `--matched-baseline` 的 ImageNet-1K V1 初始化 | [torchvision 官方权重](https://download.pytorch.org/models/resnet18-f37072fd.pth) |
| `model/resnet18_dan.pth` | DAN 原训练配方的 MS-Celeb 主干初始化 | [DAN 作者仓库 Preparation](https://github.com/yaoing/DAN#preparation) |

## ImageNet 初始化

在项目根目录运行以下 PowerShell 命令，从 TorchVision 下载 `ResNet18_Weights.IMAGENET1K_V1` 并保存为训练脚本使用的文件名。

```powershell
Invoke-WebRequest -Uri 'https://download.pytorch.org/models/resnet18-f37072fd.pth' -OutFile '.\model\resnet18-baseline.pth'
```

## MS-Celeb 初始化

从 [DAN 作者的 MSCeleb 下载入口](https://drive.google.com/file/d/1u2NtY-5DVlTunfN4yxfxys5n8uh7sc3n/view?usp=sharing) 下载 `resnet18_msceleb.pth`，将文件放进项目的 `model/`，重命名为 `resnet18_dan.pth`。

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

如果上游更新下载文件导致哈希不同，请先核实文件版本与权重格式。权重使用和再分发以对应上游说明为准。放置完毕后，参见 [实验运行指南](../docs/experiments.md)。

