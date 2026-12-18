# 训练、评估与实验图

以下命令均从项目根目录执行。先按主 README 完成 GPU 环境安装。用真实数据训练前，再准备 [RAF-DB](../datasets/README.md) 和 [初始化权重](../model/README.md)。

## 从训练日志绘制曲线

将 `path/to/training.log` 换成你保存的训练日志路径，即可绘制 Accuracy 和 Loss 曲线。

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python evaluation/plot_training_curves.py --log path/to/training.log --output-dir checkpoints/visualizations/curves
```

输出目录包含 `accuracy.png` 和 `loss.png`。如果日志的逐轮评估使用官方测试集，可加上 `--eval-label "Official test split"` 修改图例。

## 重新训练

**ResNet18 冻结训练与 BN 校准**

```powershell
.\.venv\Scripts\python.exe training/train_resnet18.py --raf_path datasets/raf-basic --epochs 40 --batch_size 32 --workers 2 --seed 42
```

默认入口使用 ImageNet 初始化，固定至 layer3，只更新 layer4 和分类层。SGD 的初始学习率为 0.0125，动量为 0.9，权重衰减为 0.0001，每 10 轮把学习率乘以 0.1。使用 12,271 张训练图像，每轮在 3,068 张官方测试图像上评估。

每次运行在 `checkpoints/resnet18_runs/` 下新建目录。`last.pth` 包含最近一轮及优化器状态，`best.pth` 按普通准确率选取。训练结束后，程序用未增强的训练图像重估末轮模型 layer4 的 BN 统计量，另存为 **`calibrated.pth`**。在默认设置下会加载它重新评估，输出 `result.json` 和 `predictions.csv`。训练时可用 `--resume` 指向同一方案的 `last.pth`，`--epochs` 应大于断点轮次。

**复测已训练好的 ResNet18**

按[权重说明](../weights/README.md)把 `resnet18-rafdb-8328.zip` 解压到项目根目录，再执行以下命令。读取 checkpoint 内保存的归一化参数，无需启用历史归一化选项。

```powershell
.\.venv\Scripts\python.exe evaluation/plot_confusion_matrix.py --checkpoint weights/resnet18_8328/calibrated.pth --device cuda --raf-path datasets/raf-basic --output checkpoints/visualizations/resnet18_8328.png
```

[查看记录](../results/README.md)中的指标仅对应列出的训练配置。

**DAN（MS-Celeb 初始化）**

```powershell
.\.venv\Scripts\python.exe training/train_dan.py --raf_path datasets/raf-basic --epochs 40 --batch_size 16 --workers 0 --num_head 4
```

DAN 使用 MS-Celeb 初始化，逐轮评估 RAF-DB 官方测试划分，并按原有门槛保存表现最佳的 checkpoint。ResNet18 和 DAN 的两种训练模式均使用初始学习率 `0.0125`，按 `StepLR(step_size=10, gamma=0.1)` 在每 10 轮结束后衰减。DAN 的 `--matched-baseline` 使用 ImageNet 初始化和原有共享训练流程，保持全量微调，不启用 ResNet18 专用的冻结和 BN 校准。命令参数可通过各脚本的 `--help` 查看。

历史记录中的 ResNet18 83.51% 和 DAN 89.24% 来自当时的实验配置。当前训练以各自日志报告的结果为准。[历史结果](../README.md#实验结果)

## 混淆矩阵与 Grad-CAM

下面以网页识别使用的 DAN 权重为例。若评估自己训练的模型，请把 `--checkpoint` 值改为相应权重。两个命令均使用 NVIDIA GPU。

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python evaluation/plot_confusion_matrix.py --checkpoint weights/demo/dan_expression.pth --device cuda --raf-path datasets/raf-basic --output checkpoints/visualizations/confusion_matrix.png
& $python evaluation/run_grad_cam.py --checkpoint weights/demo/dan_expression.pth --device cuda --image datasets/raf-basic/Image/aligned/test_0001_aligned.jpg --output cam_result/dan_example.png
```

混淆矩阵的行是真实类别，列是预测类别。Grad-CAM 的输入应是一张裁好的人脸图片，也可使用自己有权使用的本地图像。
