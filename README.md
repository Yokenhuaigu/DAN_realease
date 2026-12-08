# ResNet18 × DAN｜从一张人脸看懂七分类

一个基于 RAF-DB 的表情识别教学项目。用同一张示例图观察 ResNet18 的逐层计算、DAN 的多头注意力，再上传自己的照片看看模型如何分类。

[快速开始](#快速开始) · [三个网页](#三个网页) · [训练资源](#训练资源) · [实验结果](#实验结果) · [项目结构](#项目结构)

## 快速开始

> 推荐使用 Windows 64 位、Python 3.12、Git 和已安装驱动的 NVIDIA 显卡。训练、评估和网页模型推理均使用 CUDA。网页演示使用自带的示例图与演示权重，适合先体验再准备训练数据。

打开 PowerShell，依次执行下面四步。

**1. 下载项目并进入目录**

```powershell
git clone https://github.com/Yokenhuaigu/DAN_realease.git
cd DAN_realease
```

克隆成功后，`Get-ChildItem` 可以看到 `README.md`、`requirements.txt` 以及 `networks/`、`training/`、`evaluation/`、`utils/`、`web/` 等代码目录。

**2. 创建独立环境并安装依赖**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

首次安装会下载 PyTorch 2.7.1、torchvision 0.22.1 的 CUDA 11.8 构建，以及网页、训练和绘图依赖。安装后运行 `.\.venv\Scripts\python.exe -m pip check`，正常会显示 `No broken requirements found.`。完整自检和排错见 [环境配置](docs/ENVIRONMENT.md)。

**3. 启动三个页面**

```powershell
.\.venv\Scripts\python.exe web/run_demo.py
```

启动脚本会验证 `cuda:0`，打印 PyTorch 版本、CUDA 构建版本和显卡型号，并下载和校验缺少的演示权重。

如果自动下载失败，可手动下载 [演示权重 `demo_weights.zip`](https://github.com/Yokenhuaigu/DAN_realease/releases/tag/v1.0.0)，放到项目根目录，按 [演示权重说明](weights/README.md) 核对 SHA-256 后解压，再重试启动。

```powershell
Expand-Archive -LiteralPath .\demo_weights.zip -DestinationPath .
```

**4. 打开网页**

终端显示 `请在浏览器打开 http://127.0.0.1:17862（模型设备 cuda:0）` 后，打开 [本地演示](http://127.0.0.1:17862)。页面顶部可切换三项功能。演示结束后回到终端，按 `Ctrl+C` 停止。

## 三个网页

![ResNet18 网络可视化实拍，含示例照片、各层通道与特征图](docs/images/resnet18.png)

| 页面 | 地址 | 可以体验什么 |
| --- | --- | --- |
| ResNet18 结构可视化 | `/` | 从输入照片跟踪卷积、残差块、池化和七分类。点击节点查看算子和特征通道。 |
| DAN 注意力可视化 | `/dan` | 查看四个注意力头的空间与通道计算，以及头间融合如何影响最终分类。 |
| 照片表情识别 | `/expression/` | 上传一张照片，查看人脸框与七类表情概率。 |

| DAN 多头注意力 | 统一站点的照片识别 |
| --- | --- |
| ![DAN 页面实拍](docs/images/dan.png) | ![照片表情识别页面实拍](docs/images/expression.png) |

识别流程先用 OpenCV 在本机定位人脸，再由 DAN 在 CUDA 上完成七分类。照片处理由本机服务完成。

## 实验结果

这组结果来自 **2026 年 11 月 16 日** 留存的逐轮训练记录。两套模型各运行 **40 轮**。

| 模型 | 最佳评估轮次 | 准确率 | 平衡准确率 |
| --- | ---: | ---: | ---: |
| ResNet18 | 22 | 83.51% | 72.74% |
| DAN | 13 | 89.24% | 81.69% |

两套实验的初始化权重、学习率和损失目标存在差异，历史 ResNet18 也采用了不同的评估归一化配置。两项数字描述当时的完整配置。

[演示权重](weights/README.md) · [训练、评估和绘图](docs/experiments.md)



## 项目结构

```text
DAN_realease/
├── networks/                           # 模型结构定义
│   ├── resnet18.py                     # ResNet18 主干与七分类网络
│   └── dan.py                          # DAN 网络与多头注意力模块
├── training/                           # 模型训练与验证脚本
│   ├── train_resnet18.py               # ResNet18 基线训练、续训和评估
│   └── train_dan.py                    # DAN 原配方训练与匹配基线实验
├── ablation/                           # 受控消融实验（每个实验独立文件夹）
│   ├── common.py                       # 共用 MS-Celeb 主干加载与训练评估流程
│   ├── run_all.py                      # 按组批量运行入口
│   ├── summarize.py                    # 结果汇总表与对比图生成脚本
│   ├── A0_baseline_resnet18/           # A0: ResNet18 基线
│   ├── A1_sa_only/                     # A1: 4 头仅空间注意力 SA
│   ├── A2_ca_only/                     # A2: 4 头仅通道注意力 CA
│   ├── A3_sa_ca/                       # A3: 4 头完整交叉注意力 SA+CA
│   ├── A4_dan_full/                    # A4: 4 头完整 DAN（含 PartitionLoss）
│   ├── B1_heads_1/                     # B1: 单头 DAN (K=1)
│   ├── B2_heads_2/                     # B2: 双头 DAN (K=2)
│   └── B3_heads_8/                     # B3: 八头 DAN (K=8)
├── evaluation/                         # 模型评估与可视化脚本
│   ├── raf_inference.py                # 评估与绘图脚本共用的权重加载
│   ├── plot_training_curves.py         # 从逐轮日志绘制 Accuracy 与 Loss
│   ├── plot_confusion_matrix.py        # 计算并绘制七类混淆矩阵
│   └── run_grad_cam.py                 # 为单张人脸生成 Grad-CAM 热图
├── utils/                              # 公共运行时工具
│   ├── gpu_runtime.py                  # 各入口共用的 CUDA 自检
│   └── demo_assets.py                  # 演示权重位置与下载校验配置
├── web/                                # 网页可视化与照片识别应用
│   ├── run_demo.py                     # 三个网页的统一启动入口
│   ├── explainer/                      # ResNet18 & DAN 结构可视化页面与共享导航
│   │   ├── app.py                      # 提供两套网络的页面、追踪数据和算子接口
│   │   ├── explainer.py                # ResNet18 特征图与算子明细
│   │   ├── dan_explainer.py            # DAN 主干、注意力和融合明细
│   │   ├── recognition.py              # 两种模型的构建、预处理和推理
│   │   ├── assets/                     # 固定示例照片
│   │   ├── templates/                  # 页面布局与导航模板
│   │   └── static/                     # 交互式图表、特征图和样式
│   └── expression/                     # 照片表情识别页面
│       ├── app.py                      # 上传与预测接口
│       ├── classifier.py               # OpenCV 人脸检测与 DAN 分类
│       ├── templates/                  # 识别页面模板
│       └── static/                     # 上传交互脚本与样式
├── tests/                              # 全部前后端自动化测试
├── docs/                               # 环境说明、实验指南及网页实拍截图
│   ├── ENVIRONMENT.md                  # 环境自检、排错及开发测试
│   ├── experiments.md                  # 训练、评估与实验图运行指南
│   └── images/                         # 网页实拍截图
├── weights/                            # 演示权重说明及本地解压目录
├── model/                              # 初始化权重说明及本地存放目录
├── datasets/                           # 数据集获取与摆放说明
├── requirements.txt                    # Python 运行依赖与 CUDA 版本
├── requirements-dev.txt                # 开发者运行自动化测试所需的依赖
├── environment.yml                     # Conda 用户的可选环境定义
├── pytest.ini                          # Pytest 配置
├── .gitignore                          # 排除本地数据、权重、虚拟环境和运行产物
└── LICENSE                             # 项目许可证
```

训练与绘图运行后会在本地生成 `checkpoints/` 和 `cam_result/` 等输出目录。
