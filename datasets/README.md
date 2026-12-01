# RAF-DB Basic Expressions 数据集

本项目的完整训练与测试使用 RAF-DB 的 **Basic Expressions** 七类数据，包括原始划分标签和对齐后的人脸图片。下面是作者项目、原始实现及论文。

- [RAF-DB 作者项目页](http://www.whdeng.cn/RAF/model1.html)
- [DAN 作者提供的 RAF-DB 获取说明](https://github.com/yaoing/DAN#preparation)
- [RAF-DB 原始论文](https://openaccess.thecvf.com/content_cvpr_2017/html/Li_Reliable_Crowdsourcing_and_CVPR_2017_paper.html)

## 下载和摆放（推荐：仓库 Release 附件）

数据集已随本仓库的 GitHub Release 发布，以后统一从附件下载：

1. 打开 [Releases 页面](https://github.com/Yokenhuaigu/DAN_realease/releases)，在 `raf-basic-v1` 中下载附件 `raf-basic.zip`（约 60 MB，SHA-256 见下方校验）。
2. 在项目根目录解压到 `datasets/`：

```powershell
Expand-Archive -LiteralPath .\raf-basic.zip -DestinationPath .\datasets
```

3. 确认目录与下面的示例一致。

```text
datasets/
├── README.md
└── raf-basic/
    ├── EmoLabel/
    │   └── list_patition_label.txt
    └── Image/
        └── aligned/
            ├── train_00001_aligned.jpg
            ├── test_0001_aligned.jpg
            └── ...
```

使用标签文件原名 `list_patition_label.txt`。在项目根目录用 PowerShell 确认这两个路径存在。

```powershell
Test-Path .\datasets\raf-basic\EmoLabel\list_patition_label.txt
Test-Path .\datasets\raf-basic\Image\aligned
```

两个命令都应显示 `True`。标准七类划分为 **12,271 张训练图像和 3,068 张测试图像**。随后按 [训练和评估指南](../docs/experiments.md) 准备初始化权重并执行训练。

### 附件校验

- 文件：`raf-basic.zip`（62,976,504 字节）
- SHA-256：`09bb35c1536db727998c6d537608adba526368f2b03af27b830bb9a8870dc550`

```powershell
Get-FileHash .\raf-basic.zip -Algorithm SHA256
```

## 注意事项（许可与来源）

- **用途限制**：RAF-DB 版权归原作者（Shan Li 等）所有，仅限非商业学术研究使用；官方条款禁止向第三方再分发。请勿把本附件再次上传、传播或用于任何商业目的。
- **引用要求**：使用本数据集发表论文或报告时，请引用 RAF-DB 原始论文（Li et al., CVPR 2017，链接见上）。
- **官方渠道**：正式获取方式为 [作者项目页](http://www.whdeng.cn/RAF/model1.html) 的申请流程（需大学邮箱）。如官方渠道可用，建议以官方发布为准。
- **附件来源**：本附件由第三方镜像整理重建为项目所需结构（`Image/aligned` + `EmoLabel`），已逐类核对图片数量与官方 Basic 划分一致（训练 12,271 / 测试 3,068，全部为 100×100 对齐人脸），仅作为研究复现的便利存档。
