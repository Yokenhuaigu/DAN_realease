# DAN 消融实验（RAF-DB）

`A0_baseline_resnet18` 使用 ResNet18 原始预训练权重 **`model/resnet18-baseline.pth`**（全网统一 `1×` 学习率），`A1~A4` 与 `B1~B3` 统一使用 `dan_pro` 的 **MS-Celeb 预训练权重（`model/resnet18_dan.pth`）**（非主干头部 `5×` 学习率）。全部 8 组实验使用 **RAF-DB 官方全量训练集（12,271 张）训练、官方测试集（3,068 张）逐轮评估**，初始学习率 `lr=0.0125`，配合 `StepLR(step_size=10, gamma=0.1)` 阶梯下降。

## 目录结构

每个消融实验独立一个文件夹，内含该实验专用的 `model.py` 和可直接执行的 `train.py`：

```text
ablation/
├── common.py                  # 共用主干加载与训练验证测试循环
├── run_all.py                 # 按组批量运行并自动生成汇总与对比图
├── summarize.py               # 单独汇总已有实验结果并绘图
├── A0_baseline_resnet18/      # Group A: ResNet18 基线（resnet18-baseline.pth, CE）
├── A1_sa_only/                # Group A: 4 头仅空间注意力 SA（resnet18_dan.pth, CE + AffinityLoss）
├── A2_ca_only/                # Group A: 4 头仅通道注意力 CA（resnet18_dan.pth, CE + AffinityLoss）
├── A3_sa_ca/                  # Group A: 4 头完整交叉注意力 SA+CA（resnet18_dan.pth, CE + AffinityLoss）
├── A4_dan_full/               # Group A: 4 头完整 DAN（resnet18_dan.pth, CE + AffinityLoss + PartitionLoss）
├── B1_heads_1/                # Group B: 1 头 DAN（resnet18_dan.pth, CE + AffinityLoss）
├── B2_heads_2/                # Group B: 2 头 DAN（resnet18_dan.pth, CE + AffinityLoss + PartitionLoss）
└── B3_heads_8/                # Group B: 8 头 DAN（resnet18_dan.pth, CE + AffinityLoss + PartitionLoss）
```

## 实验矩阵

### Group A：注意力模块与多头约束消融

| 目录 / 实验 ID | 预训练权重 | 注意力结构 | 头数 $K$ | AffinityLoss | PartitionLoss | 对照目的 |
| --- | --- | --- | ---: | :---: | :---: | --- |
| `A0_baseline_resnet18` | `resnet18-baseline.pth` | 无（GAP + FC） | 0 | — | — | ResNet18 原始基线对照 |
| `A1_sa_only` | `resnet18_dan.pth` | 仅空间注意力 `SA` | 4 | ✓ | — | 移除通道注意力 CA |
| `A2_ca_only` | `resnet18_dan.pth` | 仅通道注意力 `CA` | 4 | ✓ | — | 移除空间注意力 SA |
| `A3_sa_ca` | `resnet18_dan.pth` | 完整 `SA + CA` | 4 | ✓ | — | 对比 `A1` 量化 CA 增益；对比 `A2` 量化 SA 增益 |
| `A4_dan_full` | `resnet18_dan.pth` | 完整 `SA + CA` | 4 | ✓ | ✓ | 对比 `A3` 量化 PartitionLoss 增益；对比 `A0` 看总提升 |

### Group B：注意力头数敏感性分析（$K=4$ 复用 `A4_dan_full`）

| 目录 / 实验 ID | 头数 $K$ | AffinityLoss | PartitionLoss |
| --- | ---: | :---: | :---: |
| `B1_heads_1` | 1 | ✓ | — |
| `B2_heads_2` | 2 | ✓ | ✓ |
| `A4_dan_full`（复用） | 4 | ✓ | ✓ |
| `B3_heads_8` | 8 | ✓ | ✓ |

## 运行方式

以下命令均在项目根目录执行：

**1. 单独运行某一个消融实验**

```powershell
.\.venv\Scripts\python.exe ablation/A0_baseline_resnet18/train.py --epochs 40 --batch-size 32 --workers 0
.\.venv\Scripts\python.exe ablation/A1_sa_only/train.py --epochs 40 --batch-size 32 --workers 0
.\.venv\Scripts\python.exe ablation/A4_dan_full/train.py --epochs 40 --batch-size 32 --workers 0
```

**2. 按组或全部批量运行（默认跳过已完成实验）**

```powershell
# 只跑 Group A（5 个实验）
.\.venv\Scripts\python.exe ablation/run_all.py --group A --epochs 40 --batch-size 32 --workers 0

# 只跑 Group B（3 个新增 + 复用 A4）
.\.venv\Scripts\python.exe ablation/run_all.py --group B --epochs 40 --batch-size 32 --workers 0

# 一次跑完 Group A + Group B 全部 8 个实验
.\.venv\Scripts\python.exe ablation/run_all.py --group all --epochs 40 --batch-size 32 --workers 0
```

**3. 单独重新生成汇总表与对比图**

```powershell
.\.venv\Scripts\python.exe ablation/summarize.py
```

## 输出产物

默认输出到 `checkpoints/ablation_runs/`（不保存逐轮 `.log` 文件）：
- 每个实验子目录保存：`best.pth`、`metrics.json`（含逐轮 Loss/Accuracy 历史）、`curves.png`
- 汇总产物保存在输出根目录：`summary.csv`、`summary.md`、`ablation_loss_curves.png`、`ablation_accuracy_curves.png`、`ablation_comparison.png`、`per_class_recall.png`、`confusion_matrices.png`
