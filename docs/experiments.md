# 训练、评估与实验图

以下命令均从项目根目录执行。先按主 README 完成 GPU 环境安装。用真实数据训练前，再准备 [RAF-DB](../datasets/README.md) 和 [初始化权重](../model/README.md)。

## 重新生成历史曲线

仓库已经包含 2026 年 11 月 16 日的日志和逐轮指标。运行下面的命令即可重绘 Accuracy 与 Loss。

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python plot_training_curves.py --log examples/rafdb-2026-11-16/logs/resnet18-epochs.txt --eval-label "Official test split" --output-dir checkpoints/visualizations/curves/resnet18
& $python plot_training_curves.py --log examples/rafdb-2026-11-16/logs/dan-epochs.txt --eval-label "Official test split" --output-dir checkpoints/visualizations/curves/dan
```

两个输出目录各有 `accuracy.png` 和 `loss.png`。`examples/` 中同时提供 [同批实验曲线和逐轮 CSV](../examples/rafdb-2026-11-16/)。

## 重新训练

**ResNet18 基线**

```powershell
.\.venv\Scripts\python.exe Resnet18.py --raf_path datasets/raf-basic --epochs 40 --batch_size 16 --workers 0
```

当前基线从 RAF-DB 官方训练划分内分出验证集，最终再在测试划分上评估，输出保存在 `checkpoints/resnet18_runs/` 的新目录中。

**DAN 原训练配方**

```powershell
.\.venv\Scripts\python.exe dan_pro.py --raf_path datasets/raf-basic --epochs 40 --batch_size 16 --workers 0 --num_head 4
```

DAN 使用 MS-Celeb 初始化，按原配方逐轮评估 RAF-DB 官方测试划分，并按原有门槛保存表现最佳的 checkpoint。需要使用一致的初始化、预处理和数据划分时，可以让 DAN 使用 `--matched-baseline`，同时为两套模型显式指定相同的 `--seed`、`--val-fraction` 和训练超参数。命令参数可通过各脚本的 `--help` 查看。

历史记录中的 ResNet18 83.51% 和 DAN 89.24% 来自当时的实验配置。当前训练命令应按各自日志报告结果。[历史结果与配置](../examples/rafdb-2026-11-16/results.md)

## 混淆矩阵与 Grad-CAM

下面以网页识别使用的 DAN 权重为例。若评估自己训练的模型，请把 `--checkpoint` 值改为相应权重。两个命令均使用 NVIDIA GPU。

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python plot_confusion_matrix.py --checkpoint weights/demo/dan_expression.pth --device cuda --raf-path datasets/raf-basic --output checkpoints/visualizations/confusion_matrix.png
& $python run_grad_cam.py --checkpoint weights/demo/dan_expression.pth --device cuda --image datasets/raf-basic/Image/aligned/test_0001_aligned.jpg --output cam_result/dan_example.png
```

混淆矩阵的行是真实类别，列是预测类别。Grad-CAM 的输入应是一张裁好的人脸图片，也可使用自己有权使用的本地图像。
