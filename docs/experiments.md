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

**ResNet18 基线**

```powershell
.\.venv\Scripts\python.exe training/train_resnet18.py --raf_path datasets/raf-basic --epochs 40 --batch_size 16 --workers 0
```

当前基线从 RAF-DB 官方训练划分内分出验证集，最终再在测试划分上评估，输出保存在 `checkpoints/resnet18_runs/` 的新目录中。

**DAN 原训练配方**

```powershell
.\.venv\Scripts\python.exe training/train_dan.py --raf_path datasets/raf-basic --epochs 40 --batch_size 16 --workers 0 --num_head 4
```

DAN 使用 MS-Celeb 初始化，按原配方逐轮评估 RAF-DB 官方测试划分，并按原有门槛保存表现最佳的 checkpoint。需要使用一致的初始化、预处理和数据划分时，可以让 DAN 使用 `--matched-baseline`，同时为两套模型显式指定相同的 `--seed`、`--val-fraction` 和训练超参数。命令参数可通过各脚本的 `--help` 查看。

历史记录中的 ResNet18 83.51% 和 DAN 89.24% 来自当时的实验配置。当前训练以各自日志报告的结果为准。[历史结果](../README.md#实验结果)

## 混淆矩阵与 Grad-CAM

下面以网页识别使用的 DAN 权重为例。若评估自己训练的模型，请把 `--checkpoint` 值改为相应权重。两个命令均使用 NVIDIA GPU。

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python evaluation/plot_confusion_matrix.py --checkpoint weights/demo/dan_expression.pth --device cuda --raf-path datasets/raf-basic --output checkpoints/visualizations/confusion_matrix.png
& $python evaluation/run_grad_cam.py --checkpoint weights/demo/dan_expression.pth --device cuda --image datasets/raf-basic/Image/aligned/test_0001_aligned.jpg --output cam_result/dan_example.png
```

混淆矩阵的行是真实类别，列是预测类别。Grad-CAM 的输入应是一张裁好的人脸图片，也可使用自己有权使用的本地图像。
