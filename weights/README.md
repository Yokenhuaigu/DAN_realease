# 模型权重与校验

## 实验模型

从 [GitHub Release](https://github.com/Yokenhuaigu/DAN_realease/releases/tag/resnet18-rafdb-20261218) 下载所需的压缩包。校验文件见 [SHA256SUMS.txt](SHA256SUMS.txt)，解压后每个文件的大小、路径与 SHA-256 见 [files.csv](files.csv)。

| 压缩包 | 内容 | 解压到项目根目录后的路径 |
| --- | --- | --- |
| [resnet18-rafdb-8328.zip](https://github.com/Yokenhuaigu/DAN_realease/releases/download/resnet18-rafdb-20261218/resnet18-rafdb-8328.zip) | 第 40 轮校准后的推理模型 | `weights/resnet18_8328/calibrated.pth` |
| [resnet18-training.zip](https://github.com/Yokenhuaigu/DAN_realease/releases/download/resnet18-rafdb-20261218/resnet18-training.zip) | 最佳轮与末轮，续训使用 last.pth | `weights/resnet18_8328/{best,last}.pth` |
| [resnet18-comparisons.zip](https://github.com/Yokenhuaigu/DAN_realease/releases/download/resnet18-rafdb-20261218/resnet18-comparisons.zip) | 全量微调、冻结至 layer2 的对照模型 | `weights/comparisons/{full,freeze2}/{best,last}.pth` |

在项目根目录打开 PowerShell，下载、校验并解压最终推理模型。

```powershell
$archive = Join-Path $env:TEMP 'resnet18-rafdb-8328.zip'
Invoke-WebRequest -Uri 'https://github.com/Yokenhuaigu/DAN_realease/releases/download/resnet18-rafdb-20261218/resnet18-rafdb-8328.zip' -OutFile $archive
$expected = (Get-Content -LiteralPath .\weights\SHA256SUMS.txt | Where-Object { $_.EndsWith('  resnet18-rafdb-8328.zip') }) -split '  '
if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash -ne $expected[0]) { throw '权重包校验失败' }
Expand-Archive -LiteralPath $archive -DestinationPath .
```

[复测 ResNet18](../docs/experiments.md) · [初始化权重](../model/README.md)

对照模型保留了各自训练时的优化器和冻结配置，不能当作当前默认冻结方案的续训断点。

## 网页演示权重

统一网页服务使用下面三份整网七分类权重。

| 运行文件 | 用途 | 当前来源 |
| --- | --- | --- |
| `weights/demo/resnet18_explainer.pth` | ResNet18 网络可视化 | 2026-11-02 本地微调 epoch4（官方测试 85.04%） |
| `weights/demo/dan_explainer.pth` | DAN 多头注意力与融合可视化 | 从头训练 epoch124（官方测试 79.99%） |
| `weights/demo/dan_expression.pth` | 上传照片的七类表情识别 | 同上（与 dan_explainer 同一份 DAN 权重） |

> 说明：原始 2026-11-16 演示权重（`resnet18_epoch16_acc0.8722…`、`rafdb_epoch26_acc0.8846…`、`rafdb_epoch13_acc0.8924…`）本机已佚。当前 Release `v1.0.0` 的 `demo_weights.zip` 为重新导出的**预览权重**。实验权重与演示权重分别保存。[历史实验结果](../results/history/rafdb-2026-11-16/results.md)

### 放置方式

演示权重已发布在仓库 Releases 的 `v1.0.0` 附件 `demo_weights.zip`，公开状态以 [GitHub Releases](https://github.com/Yokenhuaigu/DAN_realease/releases) 页面为准。`utils/demo_assets.py` 已配置下载直链与 SHA-256：缺少本地权重时，启动程序会自动下载并校验。

`demo_weights.zip` 大小为 188,308,619 字节（约 179.58 MiB）。手动放置时，将压缩包放到项目根目录，核对 SHA-256 为 `9fc3c94ffa689818a5bf67d07cb905ea49952e2f5febecbd0b0ece54a2055161`，再解压。

```powershell
Get-FileHash -Algorithm SHA256 -LiteralPath .\demo_weights.zip
Expand-Archive -LiteralPath .\demo_weights.zip -DestinationPath .
Get-ChildItem -LiteralPath .\weights\demo -File
```

最后一条命令应看到表中的三个文件名。启动程序会优先读取本地权重；缺失时按配置的下载地址自动获取并校验。

上述权重用于演示。若要重新训练，请准备 [初始化权重](../model/README.md) 和 [RAF-DB 数据集](../datasets/README.md)。
