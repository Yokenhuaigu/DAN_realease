# RAF-DB Basic Expressions 数据集

本项目的完整训练与测试使用 RAF-DB 的 **Basic Expressions** 七类数据，包括原始划分标签和对齐后的人脸图片。下面是作者项目、原始实现及论文。

- [RAF-DB 作者项目页](https://www.whdeng.cn/raf/model1.html)
- [DAN 作者提供的 RAF-DB 获取说明](https://github.com/yaoing/DAN#preparation)
- [RAF-DB 原始论文](https://openaccess.thecvf.com/content_cvpr_2017/html/Li_Reliable_Crowdsourcing_and_CVPR_2017_paper.html)

## 下载和摆放

1. 打开作者项目页，按页面要求申请或下载 **Basic Expressions** 及对应的对齐图片和标签，阅读并遵守数据许可。若项目页暂时无法访问，可通过原论文列出的作者联系方式查询当前获取渠道。
2. 在本机解压，找到包含 `Image` 和 `EmoLabel` 的 `raf-basic` 文件夹。
3. 把这个文件夹移到项目的 `datasets/` 下，确认目录与下面的示例一致。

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

使用标签文件原名 `list_patition_label.txt`。如果下载的压缩包带有外层目录，找到实际的 `raf-basic` 后再复制。在项目根目录用 PowerShell 确认这两个路径存在。

```powershell
Test-Path .\datasets\raf-basic\EmoLabel\list_patition_label.txt
Test-Path .\datasets\raf-basic\Image\aligned
```

两个命令都应显示 `True`。标准七类划分为 **12,271 张训练图像和 3,068 张测试图像**。随后按 [训练和评估指南](../docs/experiments.md) 准备初始化权重并执行训练。

发布仓库仅提供获取说明和路径示例。数据许可由原作者提供，取得数据后请按对应条款使用。
