# 网页演示权重

统一网页服务使用下面三份整网七分类权重。

| 运行文件 | 用途 | 原始 checkpoint |
| --- | --- | --- |
| `weights/demo/resnet18_explainer.pth` | ResNet18 网络可视化 | `resnet18_epoch16_acc0.8722000122070312_bacc0.797.pth` |
| `weights/demo/dan_explainer.pth` | DAN 多头注意力与融合可视化 | `rafdb_epoch26_acc0.8846_bacc0.8148.pth` |
| `weights/demo/dan_expression.pth` | 上传照片的七类表情识别 | `rafdb_epoch13_acc0.8924_bacc0.8169.pth` |

ResNet18、DAN 可视化使用固定演示模型。照片识别使用与 2026 年 11 月 16 日 DAN 历史曲线第 13 轮对应的 checkpoint。[历史实验结果](../examples/rafdb-2026-11-16/results.md)

## 放置方式

本次发布提供源码，演示使用维护者提供的本地压缩包。正式上传后可在仓库 Releases 的 `v1.0.0` 中查找同名附件。公开状态以 [GitHub Releases](https://github.com/Yokenhuaigu/DAN_realease/releases) 页面为准。

`demo_weights.zip` 大小为 188,375,031 字节（约 179.65 MiB）。将压缩包放到项目根目录，核对 SHA-256 为 `49390dc105538ac25066d8e5039457d631abfa972e4d5e8b2ac1365c8834ac2d`，再解压。

```powershell
Get-FileHash -Algorithm SHA256 -LiteralPath .\demo_weights.zip
Expand-Archive -LiteralPath .\demo_weights.zip -DestinationPath .
Get-ChildItem -LiteralPath .\weights\demo -File
```

最后一条命令应看到表中的三个文件名。启动程序会优先读取本地权重。如果文件缺失且配置了正式下载地址和 SHA-256，程序会自动获取并校验压缩包。

上述权重用于演示。若要重新训练，请准备 [初始化权重](../model/README.md) 和 [RAF-DB 数据集](../datasets/README.md)。
