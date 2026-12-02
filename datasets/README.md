# RAF-DB Basic Expressions 数据集

本项目使用 RAF-DB 的 **Basic Expressions** 七类子集，读取原始划分标签和对齐后的人脸图片。

## 申请与摆放

从 [RAF-DB 作者项目页](http://www.whdeng.cn/RAF/model1.html) 按要求申请 Basic Expressions。若项目页无法访问，可从 [CVPR 2017 论文](https://openaccess.thecvf.com/content_cvpr_2017/html/Li_Reliable_Crowdsourcing_and_CVPR_2017_paper.html) 查询作者联系方式。取得数据后，按提供方的使用条件使用。

先解压获准取得的档案，再将 `raf-basic` 目录放进项目的 `datasets/`。如果解压出的目录有额外的外层文件夹，找到同时含有 `EmoLabel/` 和 `Image/` 的子目录，将该子目录置于 `datasets/raf-basic/`。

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

Shan Li、Weihong Deng、JunPing Du，*Reliable Crowdsourcing and Deep Locality-Preserving Learning for Expression Recognition in the Wild*，CVPR 2017。[论文](https://openaccess.thecvf.com/content_cvpr_2017/html/Li_Reliable_Crowdsourcing_and_CVPR_2017_paper.html)

