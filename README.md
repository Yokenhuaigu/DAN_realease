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

克隆成功后，`Get-ChildItem` 可以看到 `README.md`、`requirements.txt` 和 `run_demo.py`。

**2. 创建独立环境并安装依赖**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

首次安装会下载 PyTorch 2.7.1、torchvision 0.22.1 的 CUDA 11.8 构建，以及网页、训练和绘图依赖。安装后运行 `.\.venv\Scripts\python.exe -m pip check`，正常会显示 `No broken requirements found.`。完整自检和排错见 [环境配置](ENVIRONMENT.md)。

**3. 启动三个页面**

```powershell
.\.venv\Scripts\python.exe run_demo.py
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

两套实验的初始化权重、学习率和损失目标存在差异，历史 ResNet18 也采用了不同的评估归一化配置。两项数字描述当时的完整配置。模型演示和逐轮曲线各自的权重与数据来源见 [演示权重](weights/README.md) 和 [实验记录](examples/rafdb-2026-11-16/results.md)。

| Accuracy | Loss |
| --- | --- |
| ![40 轮准确率曲线](examples/rafdb-2026-11-16/dan_resnet18_accuracy.png) | ![40 轮损失曲线](examples/rafdb-2026-11-16/dan_resnet18_loss.png) |

[逐轮指标 CSV](examples/rafdb-2026-11-16/metrics_by_epoch.csv) · [重新绘图、训练和评估](docs/experiments.md)

## 训练资源

重新训练前，按下表获取本仓库 Release 中的数据和初始化权重。完整测试集评估也需要 RAF-DB。

| 资源 | 放置位置 | 用途和获取方式 |
| --- | --- | --- |
| RAF-DB Basic Expressions | `datasets/raf-basic/` | 供两套训练和完整测试集评估使用。见 [数据下载与目录说明](datasets/README.md)。 |
| ImageNet-1K V1 权重 | `model/resnet18-baseline.pth` | 供 ResNet18 基线和 DAN `--matched-baseline` 使用。见 [ImageNet 权重下载](model/README.md#imagenet-初始化)。 |
| MS-Celeb 初始化权重 | `model/resnet18_dan.pth` | 供 DAN 原配方使用。见 [MS-Celeb 权重下载](model/README.md#ms-celeb-初始化)。 |

只运行网页时，准备 [网页演示权重](weights/README.md) 即可。数据和初始化权重就绪后，按 [训练与评估指南](docs/experiments.md) 运行对应命令。

## 项目结构

```text
DAN_realease/
├── run_demo.py                   # 三个网页的统一启动入口
├── demo_assets.py                # 演示权重位置与下载校验配置
├── gpu_runtime.py                # 各入口共用的 CUDA 自检
├── requirements.txt              # Python 运行依赖与 CUDA 版本
├── requirements-dev.txt          # 开发者运行自动化测试所需的依赖
├── environment.yml               # Conda 用户的可选环境定义
├── Resnet18.py                    # 基线模型、训练和评估
├── dan_pro.py                     # DAN 训练、验证与匹配基线实验
├── networks/dan.py                # DAN 模型和注意力模块
├── raf_inference.py               # 评估与绘图脚本共用的权重加载
├── plot_training_curves.py        # 从逐轮日志绘制 Accuracy 与 Loss
├── plot_confusion_matrix.py       # 计算并绘制混淆矩阵
├── run_grad_cam.py                # 为单张人脸生成 Grad-CAM 热图
├── web_demo/                      # 两个结构可视化页面、共享导航和网页测试
│   ├── app.py                    # 提供两套网络的页面、追踪数据和算子接口
│   ├── explainer.py              # ResNet18 特征图与算子明细
│   ├── dan_explainer.py          # DAN 主干、注意力和融合明细
│   ├── recognition.py            # 两种模型的构建、预处理和推理
│   ├── assets/                   # 固定示例照片
│   ├── templates/                # 页面布局与导航模板
│   └── static/                   # 交互式图表、特征图和样式
├── expression_web/                # 照片识别页面
│   ├── app.py                    # 上传与预测接口
│   └── classifier.py             # OpenCV 人脸检测与 DAN 分类
├── tests/                         # 评估与绘图功能测试
├── weights/                       # 演示权重说明及本地解压目录
├── model/                         # 初始化权重说明及本地存放目录
├── datasets/                      # 数据集获取与摆放说明
├── examples/rafdb-2026-11-16/       # 历史日志、逐轮指标与实验图
├── docs/                          # 实验运行指南及网页实拍截图
├── ENVIRONMENT.md                 # 环境自检、排错及开发测试
├── .gitignore                    # 排除本地数据、权重、虚拟环境和运行产物
└── LICENSE                        # 项目许可证
```

训练与绘图运行后会在本地生成 `checkpoints/` 和 `cam_result/` 等输出目录。

## 参考与许可

DAN 的网络与训练实现基于 Zhengyao Wen 等人的 [DAN 官方代码](https://github.com/yaoing/DAN)。本项目增加了 ResNet18 基线、匹配训练配置、交互式模型可视化和实验复现指南。代码保留上游版权声明与 [MIT 许可证](LICENSE)。数据和权重遵循各自来源的使用条件。

- [DAN 论文](https://arxiv.org/abs/2109.07270)
- [RAF-DB 论文及来源](datasets/README.md)
