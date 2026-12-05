# RAF-DB Basic Expressions 数据集

本项目使用 RAF-DB 的 **Basic Expressions** 七类子集，读取原始划分标签和对齐后的人脸图片。

## 下载与解压

从本仓库的 [raf-basic-v1 Release](https://github.com/Yokenhuaigu/DAN_realease/releases/tag/raf-basic-v1) 下载 [raf-basic.zip（60.1 MiB）](https://github.com/Yokenhuaigu/DAN_realease/releases/download/raf-basic-v1/raf-basic.zip)，将压缩包放在项目根目录。

在项目根目录运行以下 PowerShell 命令。校验通过后，压缩包会解压到 `datasets/`。

```powershell
$archive = '.\raf-basic.zip'
$expectedSha256 = '09bb35c1536db727998c6d537608adba526368f2b03af27b830bb9a8870dc550'
if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash -ne $expectedSha256) {
    throw 'raf-basic.zip 校验失败，请重新下载。'
}
Expand-Archive -LiteralPath $archive -DestinationPath '.\datasets'
```

压缩包自带顶层 `raf-basic/` 目录。解压后的项目目录如下。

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

## 引用

使用 RAF-DB 时请遵循数据提供方的使用条件，并引用原论文。[RAF-DB 作者项目页](http://www.whdeng.cn/RAF/model1.html)

Shan Li、Weihong Deng、JunPing Du，*Reliable Crowdsourcing and Deep Locality-Preserving Learning for Expression Recognition in the Wild*，CVPR 2017。[论文](https://openaccess.thecvf.com/content_cvpr_2017/html/Li_Reliable_Crowdsourcing_and_CVPR_2017_paper.html)

