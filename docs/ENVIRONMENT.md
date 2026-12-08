# 环境配置、CUDA 自检与排错

从项目根目录打开 PowerShell。根目录下应能看到 `requirements.txt` 和 `run_demo.py`。本说明以 **Windows 64 位、Python 3.12、NVIDIA GPU** 为运行环境。

## 安装

在 PowerShell 中先依次检查 Git、Python 和显卡驱动。三个检查会分别显示 Git 版本、`Python 3.12.x` 和 NVIDIA 显卡信息。仍需安装时，可使用官方安装入口。

- [Git for Windows](https://git-scm.com/download/win)
- [Python for Windows](https://www.python.org/downloads/windows/)（选择 3.12 系列的 Windows 64 位安装程序）
- [NVIDIA 驱动](https://www.nvidia.com/Download/index.aspx)

```powershell
git --version
py -3.12 --version
nvidia-smi
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

根依赖清单固定 PyTorch 2.7.1 和 torchvision 0.22.1 的 CUDA 11.8 构建。直接调用虚拟环境的 `python.exe` 可以避免误用系统解释器。驱动兼容性和安装包版本见 [PyTorch 官方版本记录](https://pytorch.org/get-started/previous-versions/#v271)。

## 确认 GPU 可以计算

```powershell
.\.venv\Scripts\python.exe -c "import torch; print('PyTorch:', torch.__version__, '| CUDA build:', torch.version.cuda); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0)); print('CUDA operation:', (torch.ones(2, device='cuda:0') * 2).tolist())"
```

正常时应显示 `CUDA available: True`、实际显卡型号以及 `CUDA operation: [2.0, 2.0]`。网页启动也会做一次 GPU 自检。训练、测试、网页模型推理和 Grad-CAM 均使用 CUDA。图片读取、OpenCV 人脸定位、网页渲染和从日志绘图使用普通系统资源。

## 常见问题

| 提示或现象 | 怎么检查 |
| --- | --- |
| PowerShell 找不到 `py` | 安装 Python 3.12 64 位及 Python Launcher，重开 PowerShell 后运行 `py -3.12 --version`。 |
| `nvidia-smi` 找不到或未识别显卡 | 在 Windows 设备管理器检查 NVIDIA 显卡和驱动。安装兼容的 NVIDIA 驱动后重新检查。 |
| PyTorch 版本缺少 `+cu118`，或 `CUDA available: False` | 确认使用项目自己的 `.venv\Scripts\python.exe`。核对驱动和依赖清单，必要时在新虚拟环境按安装步骤重装。 |
| 缺少演示权重 | 核对三个 `.pth` 文件是否直接位于 `weights/demo/`。已取得压缩包时，从项目根目录解压，然后重试。 |
| 端口 17862 已占用 | 运行 `.\.venv\Scripts\python.exe run_demo.py --port 17863`，再打开 `http://127.0.0.1:17863`。 |
| 训练时显存不足 | 降低 `--batch_size`。Windows 环境下可以先用 `--workers 0` 排除多进程读取问题。 |

## 维护者运行测试

安装开发依赖并运行 Python 测试。

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q tests web_demo/tests expression_web/tests
```

浏览器侧的纯 JavaScript 测试需要 Node.js。

```powershell
node --test web_demo/tests/frontend.test.mjs
```

模型相关验收需要已准备的演示权重和可用的 NVIDIA GPU。报告结果时列出跳过项与原因，并通过实际打开三页、查看算子和上传示例照片验证用户流程。相关资源见 [演示权重说明](weights/README.md)。
