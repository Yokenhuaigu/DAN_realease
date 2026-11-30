# 训练初始化权重

重新训练时，将从上游合法获取的文件放到本目录。它们负责初始化主干网络。三个网页使用训练完成的七分类权重，参见 [演示权重](../weights/README.md)。

| 在项目中的路径 | 用途 | 上游来源 |
| --- | --- | --- |
| `model/resnet18-baseline.pth` | ResNet18 基线与 `--matched-baseline` 的 ImageNet-1K V1 初始化 | [torchvision 官方权重](https://download.pytorch.org/models/resnet18-f37072fd.pth) |
| `model/resnet18_dan.pth` | DAN 原训练配方的 MS-Celeb 主干初始化 | [DAN 作者仓库 Preparation](https://github.com/yaoing/DAN#preparation) |

下载后重命名到表中的路径。可以在项目根目录计算 SHA-256，并与下表的原项目权重校验值对照。

```powershell
Get-FileHash -Algorithm SHA256 -LiteralPath .\model\resnet18-baseline.pth
Get-FileHash -Algorithm SHA256 -LiteralPath .\model\resnet18_dan.pth
```

| 文件 | SHA-256 |
| --- | --- |
| `resnet18-baseline.pth` | `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec` |
| `resnet18_dan.pth` | `734341508e3ddbcd181e40da0173cf2c77cd0de3bc2455715cc1b7f42a63a6f6` |

如果上游更新下载文件导致哈希不同，请先核实文件版本与权重格式。权重使用和再分发以对应上游说明为准。放置完毕后，参见 [实验运行指南](../docs/experiments.md)。
